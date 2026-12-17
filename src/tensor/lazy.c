#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tensor_private.h"
#include "kernel/metal/kernels.h"

///////////////////////////////////////////////////////////////////////////////
// HOW RUNNING LATER WORKS
//
// In a lazy pool, an operation only makes a tensor with a shape, and puts it at
// the end of the pool's list. Nothing is worked out until tensor_run or
// tensor_backward. By then the whole list is known, so before running it:
//
// 1. Count the steps: one for each operation forwards, then one for each
//    operation backwards.
// 2. Every result needs a buffer for its values, and maybe one for its
//    gradients. Find the first and the last step which uses each buffer.
// 3. Give each buffer a place in one block of memory. Two buffers can have the
//    same place if they're never needed at the same step.
//
// Tensors which already have values, such as parameters and the input to the
// network, stay where they are.

struct tensor_buffer
{
    size_t size, offset;  // In bytes, from the start of the block
    uint32_t first, last; // The steps it's needed for
    tensor_buffer_t *next; // The one after it in the block
};

#define STEP_NONE UINT32_MAX        // For first, until something uses it
#define STEP_END (UINT32_MAX - 1)   // For last, if it's kept afterwards

// What each operation is called in a printed list
static const char *names[] = {
    [OP_NONE] = "none",
    [OP_VIEW] = "view",
    [OP_ADD] = "add",
    [OP_SUB] = "sub",
    [OP_MUL] = "mul",
    [OP_MATMUL] = "matmul",
    [OP_MATMUL_T] = "matmul_t",
    [OP_TANH] = "tanh",
    [OP_SIGMOID] = "sigmoid",
    [OP_RELU] = "relu",
    [OP_GELU] = "gelu",
    [OP_SILU] = "silu",
    [OP_SUM] = "sum",
    [OP_MEAN] = "mean",
    [OP_MSE] = "mse",
    [OP_SOFTMAX] = "softmax",
    [OP_CROSS_ENTROPY] = "cross_entropy",
    [OP_UNFOLD] = "unfold",
    [OP_MAXPOOL2D] = "maxpool2d",
    [OP_TRANSPOSE] = "transpose",
    [OP_LAYERNORM] = "layernorm",
    [OP_RMSNORM] = "rmsnorm",
    [OP_ROTATE] = "rotate",
    [OP_GATHER] = "gather",
};

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// A view has no buffers of its own, so find the tensor which does
static tensor_t *lazy_owner(tensor_t *t)
{
    while (t != NULL && t->pending && t->op == OP_VIEW)
    {
        t = t->a;
    }
    return t;
}

// Note that a buffer is needed at a step. It's NULL for a tensor which isn't in
// the list.
static void lazy_use(tensor_buffer_t *buffer, uint32_t step)
{
    if (buffer == NULL)
    {
        return;
    }
    if (buffer->first == STEP_NONE || step < buffer->first)
    {
        buffer->first = step;
    }
    if (step > buffer->last)
    {
        buffer->last = step;
    }
}

static void lazy_use_values(tensor_t *t, uint32_t step)
{
    t = lazy_owner(t);
    if (t != NULL)
    {
        lazy_use(t->value_buffer, step);
    }
}

static void lazy_use_grad(tensor_t *t, uint32_t step)
{
    t = lazy_owner(t);
    if (t != NULL)
    {
        lazy_use(t->grad_buffer, step);
    }
}

// Find the steps at which each buffer is needed
static void lazy_lifetimes(tensor_pool_t *pool, tensor_t *back)
{
    uint32_t step = 0;
    for (tensor_t *t = pool->first; t != NULL; t = t->later, step++)
    {
        t->step = step;
        lazy_use_values(t, step);
        lazy_use_values(t->a, step);
        lazy_use_values(t->b, step);
    }
    for (tensor_t *t = back; t != NULL; t = t->next, step++)
    {
        if (t->op == OP_VIEW)
        {
            // Nothing to do, unless it's the loss: its gradient is set here, and
            // the rest of its owner's have to be zero by then
            lazy_use_grad(t == back ? t : NULL, step);
            continue;
        }
        bool self, a, b;
        tensor_op_backward_reads(t, &self, &a, &b);
        lazy_use_values(self ? t : NULL, step);
        lazy_use_values(a ? t->a : NULL, step);
        lazy_use_values(b ? t->b : NULL, step);

        // Its own gradient is finished, and is added to those of its inputs
        lazy_use_grad(t, step);
        lazy_use_grad(t->a, step);
        lazy_use_grad(t->b, step);
    }
}

// Give a buffer the first place which is large enough, skipping the buffers
// which are needed at the same time. The list is in order of offset.
static void lazy_place(tensor_buffer_t **list, tensor_buffer_t *buffer)
{
    buffer->offset = 0;
    for (tensor_buffer_t *other = *list; other != NULL; other = other->next)
    {
        if (other->last < buffer->first || buffer->last < other->first)
        {
            continue; // Never needed at the same time
        }
        if (buffer->offset + buffer->size <= other->offset)
        {
            break; // It fits before this one
        }
        if (other->offset + other->size > buffer->offset)
        {
            buffer->offset = other->offset + other->size;
        }
    }
    while (*list != NULL && (*list)->offset < buffer->offset)
    {
        list = &(*list)->next;
    }
    buffer->next = *list;
    *list = buffer;
}

static int lazy_compare_sizes(const void *x, const void *y)
{
    const tensor_buffer_t *a = *(tensor_buffer_t *const *)x, *b = *(tensor_buffer_t *const *)y;
    if (a->size != b->size)
    {
        return a->size < b->size ? 1 : -1;
    }
    return a->first < b->first ? -1 : a->first > b->first;
}

// Give every buffer a place, and return the size of the block. The largest go
// first, as small ones can fit into the gaps which are left.
static size_t lazy_plan(tensor_buffer_t *buffers, tensor_buffer_t **sorted, uint32_t n)
{
    uint32_t used = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        if (buffers[i].first != STEP_NONE)
        {
            sorted[used++] = &buffers[i];
        }
    }
    qsort(sorted, used, sizeof(sorted[0]), lazy_compare_sizes);
    tensor_buffer_t *list = NULL;
    size_t size = 0;
    for (uint32_t i = 0; i < used; i++)
    {
        lazy_place(&list, sorted[i]);
        size_t end = sorted[i]->offset + sorted[i]->size;
        size = end > size ? end : size;
    }
    return size;
}

// These return how many letters they printed, to line up what comes next
static int lazy_print_shape(const tensor_t *t)
{
    int width = printf("[");
    for (uint8_t i = 0; i < t->ndims; i++)
    {
        width += printf(i ? ",%u" : "%u", t->dims[i]);
    }
    return width + printf("]");
}

// An input is the number of an earlier step, or the shape of a tensor which
// already has values
static int lazy_print_input(const tensor_t *t)
{
    return t->pending ? printf(" %u", t->step + 1) : printf(" ") + lazy_print_shape(t);
}

static void lazy_print_buffer(int width, const char *name, const tensor_buffer_t *buffer)
{
    if (buffer != NULL)
    {
        printf("%*s%s in bytes %zu-%zu", width < 36 ? 36 - width : 2, "", name, buffer->offset, buffer->offset + buffer->size - 1);
    }
    printf("\n");
}

// Print every step, with the memory which each result uses
static void lazy_print(tensor_pool_t *pool, tensor_t *back, size_t size)
{
    uint32_t step = 0;
    for (tensor_t *t = pool->first; t != NULL; t = t->later)
    {
        int width = printf("%4u  %s", ++step, names[t->op]);
        width += lazy_print_input(t->a);
        width += t->b ? lazy_print_input(t->b) : 0;
        width += printf(" -> ");
        width += lazy_print_shape(t);
        lazy_print_buffer(width, "values", t->value_buffer);
    }
    for (tensor_t *t = back; t != NULL; t = t->next)
    {
        if (t->pending && t->op != OP_VIEW)
        {
            int width = printf("%4u  backwards from %u: %s", ++step, t->step + 1, names[t->op]);
            lazy_print_buffer(width, "gradients", t->grad_buffer);
        }
    }
    printf("      %zu bytes in total\n", size);
}

// The first time a gradient is added to, it has to start at zero
static void lazy_zero_grad(tensor_t *t, uint32_t step)
{
    t = lazy_owner(t);
    if (t != NULL && t->grad_buffer != NULL && t->grad_buffer->first == step)
    {
        tensor_fill(t->nelems, 0, t->grad);
    }
}

// Fill the buffers which aren't needed after a step with NAN. If something does
// still read them, the mistake spreads to the result, where it's easy to see.
static void lazy_check(tensor_pool_t *pool, const tensor_buffer_t *buffers, uint32_t n, char *mem, uint32_t step)
{
    for (uint32_t i = 0; (pool->lazy & TENSOR_LAZY_CHECK) && i < n; i++)
    {
        if (buffers[i].first != STEP_NONE && buffers[i].last == step)
        {
            metal_wait();
            float *values = (float *)(mem + buffers[i].offset);
            for (size_t j = 0; j < buffers[i].size / sizeof(float); j++)
            {
                values[j] = NAN;
            }
        }
    }
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

bool tensor_ready(tensor_pool_t *pool, const tensor_t *t)
{
    if (t->data != NULL || (t->pending && t->pool == pool && pool->lazy))
    {
        return true;
    }
    debug("tensor: an input has no values: %s\n", t->pending ? "it's waiting to run" : "they weren't kept, see tensor_keep");
    return false;
}

void tensor_list_add(tensor_t *t)
{
    tensor_pool_t *pool = t->pool;
    t->pending = true;
    if (pool->last != NULL)
    {
        pool->last->later = t;
    }
    else
    {
        pool->first = t;
    }
    pool->last = t;
}

bool tensor_list_run(tensor_pool_t *pool, tensor_t *t, tensor_t *back)
{
    t->keep = true;

    // Two buffers for each tensor in the list: values and gradients
    uint32_t n = 0;
    for (tensor_t *p = pool->first; p != NULL; p = p->later)
    {
        n += 2;
    }
    size_t used = tensor_pool_used(pool);
    tensor_buffer_t *buffers = tensor_pool_alloc(pool, n * sizeof(tensor_buffer_t), NULL);
    tensor_buffer_t **sorted = buffers ? tensor_pool_alloc(pool, n * sizeof(tensor_buffer_t *), NULL) : NULL;
    if (sorted == NULL)
    {
        tensor_pool_rewind(pool, used);
        return false;
    }
    uint32_t i = 0;
    for (tensor_t *p = pool->first; p != NULL; p = p->later, i += 2)
    {
        buffers[i].size = buffers[i + 1].size = p->nelems * sizeof(float);
        buffers[i].first = buffers[i + 1].first = STEP_NONE;
        p->value_buffer = p->op != OP_VIEW ? &buffers[i] : NULL;
        p->grad_buffer = p->op != OP_VIEW && p->needs_grad ? &buffers[i + 1] : NULL;
    }
    lazy_lifetimes(pool, back);

    // Keep what was asked for until the end, or everything if nothing is reused.
    // Then every buffer is needed at the end, so none of them can share.
    for (tensor_t *p = pool->first; p != NULL; p = p->later)
    {
        tensor_t *owner = lazy_owner(p);
        if (!p->keep && (pool->lazy & TENSOR_LAZY_REUSE))
        {
            continue;
        }
        if (owner->value_buffer != NULL)
        {
            owner->value_buffer->last = STEP_END;
        }
        if (owner->grad_buffer != NULL && owner->grad_buffer->first != STEP_NONE)
        {
            owner->grad_buffer->last = STEP_END;
        }
    }
    size_t size = lazy_plan(buffers, sorted, n);
    char *mem = tensor_pool_alloc_dirty(pool, size, NULL);
    if (mem == NULL)
    {
        tensor_pool_rewind(pool, used);
        return false;
    }
    if (pool->lazy & TENSOR_LAZY_PRINT)
    {
        lazy_print(pool, back, size);
    }

    // Point every tensor at its place. A view comes after what it's a view of.
    for (tensor_t *p = pool->first; p != NULL; p = p->later)
    {
        if (p->op == OP_VIEW)
        {
            p->data = p->a->data + p->offset;
            p->grad = p->needs_grad && p->a->grad ? p->a->grad + p->offset : NULL;
            continue;
        }
        p->data = (float *)(mem + p->value_buffer->offset);
        p->grad = p->grad_buffer && p->grad_buffer->first != STEP_NONE ? (float *)(mem + p->grad_buffer->offset) : NULL;
    }

    // With a batch, the steps below are only sent to the GPU, which runs them in
    // the same order. A small network is quicker on the CPU, and so is one which
    // keeps going back to the CPU for an operation in the middle.
    double work = 0;
    uint32_t waits = 0;
    bool sent = false;
    for (tensor_t *p = pool->first; p != NULL; p = p->later)
    {
        bool kernel = tensor_op_has_kernel(p);
        work += tensor_op_work(p);
        waits += sent && !kernel;
        sent = kernel && (sent || p->op != OP_VIEW);
    }
    bool batch = (pool->lazy & TENSOR_LAZY_BATCH) && tensor_list_worth(work, waits) && metal_begin();

    // Forwards, then backwards
    uint32_t step = 0;
    for (tensor_t *p = pool->first; p != NULL; p = p->later, step++)
    {
        tensor_op_forward(p);
        lazy_check(pool, buffers, n, mem, step);
    }
    for (tensor_t *p = back; p != NULL; p = p->next, step++)
    {
        // Some of these may have run straight away, before the list. Their
        // gradients still have to go further back.
        lazy_zero_grad(p->a, step);
        lazy_zero_grad(p->b, step);
        if (p == back)
        {
            tensor_fill(1, 1, p->grad); // d(loss)/d(loss) = 1
        }
        tensor_op_backward(p);
        lazy_check(pool, buffers, n, mem, step);
    }

    if (batch)
    {
        metal_end();
    }

    // What's left is like any other tensor which has values: how it was made is
    // forgotten. The rest have nothing to read, as their memory was used again.
    for (tensor_t *p = pool->first; p != NULL; p = p->later)
    {
        if (!p->keep && (pool->lazy & TENSOR_LAZY_REUSE))
        {
            p->data = p->grad = NULL;
        }
        p->pending = p->needs_grad = false;
        p->value_buffer = p->grad_buffer = NULL;
        p->op = OP_NONE;
        p->a = p->b = NULL;
    }
    pool->first = pool->last = NULL;
    return true;
}

tensor_t *tensor_keep(tensor_t *t)
{
    if (t != NULL)
    {
        t->keep = true;
    }
    return t;
}

bool tensor_run(tensor_t *t)
{
    if (t == NULL)
    {
        return false;
    }
    // Without a list, it has been run already
    return t->pending ? tensor_list_run(t->pool, t, NULL) : t->data != NULL;
}
