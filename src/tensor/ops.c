#include <math.h>
#include <string.h>
#include "tensor_private.h"
#include "kernel/cpu/kernels.h"
#include "kernel/metal/kernels.h"

///////////////////////////////////////////////////////////////////////////////
// HOW BACKPROPAGATION WORKS HERE
//
// Every tensor t made by an operation remembers the operation and its inputs
// a and b. After tensor_backward, t->grad[i] holds d(loss)/d(t[i]): how much
// the loss would change if t[i] changed a little.
//
// Each operation's backward step uses the chain rule to pass that on to its
// inputs. If t = f(a), then
//
//     d(loss)/d(a) = d(loss)/d(t) * d(t)/d(a)
//
// The first factor is t->grad, already known. The second is the local
// derivative of this one operation. The result is ADDED to a->grad, because
// a may be used by more than one operation and each use contributes.

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// Make the result of an operation. It takes part in backprop (has a grad) if
// any of its inputs does, unless that's turned off for the pool. When operations
// run later, there's no room for the values or the grad until then.
static tensor_t *tensor_result(tensor_pool_t *pool, tensor_op_t op, tensor_t *a, tensor_t *b, uint8_t ndims, const uint32_t *dims)
{
    // These can read packed numbers, but not go backwards through them
    const tensor_t *packed = op == OP_GATHER ? a : (op == OP_MATMUL && b->ndims == 2) || op == OP_MATMUL_T ? b : NULL;
    packed = packed && tensor_is_packed(packed->dtype) ? packed : NULL;
    if (packed && a->needs_grad && !pool->nograd)
    {
        debug("tensor: packed weights can't be used for training\n");
        return NULL;
    }
    if ((a && (op != OP_GATHER || a != packed) && a->dtype != TENSOR_FLOAT32) ||
        (op != OP_CROSS_ENTROPY && op != OP_GATHER && b && b != packed && b->dtype != TENSOR_FLOAT32))
    {
        debug("tensor: operation needs float32 inputs\n");
        return NULL;
    }
    if (!tensor_ready(pool, a) || (b && !tensor_ready(pool, b)))
    {
        return NULL;
    }
    tensor_t *t = pool->lazy ? tensor_alloc_shape(pool, TENSOR_FLOAT32, ndims, dims) : tensor_alloc(pool, TENSOR_FLOAT32, ndims, dims);
    if (t != NULL && pool->lazy && b && b->dtype == TENSOR_INT32)
    {
        // Labels and rows have been checked, so keep a copy. If they changed
        // before the operation runs, it could read outside of a.
        tensor_t *copy = tensor_alloc(pool, TENSOR_INT32, b->ndims, b->dims);
        b = copy ? memcpy(copy->idata, b->idata, b->nelems * sizeof(int32_t)), copy : NULL;
        t = b ? t : NULL;
    }
    if (t == NULL)
    {
        return NULL;
    }
    t->op = op;
    t->a = a;
    t->b = b;
    bool needs_grad = !pool->nograd && (a->needs_grad || (b && b->needs_grad));
    if (pool->lazy)
    {
        t->needs_grad = needs_grad;
        tensor_list_add(t);
    }
    else if (needs_grad && !tensor_alloc_grad(pool, t))
    {
        return NULL;
    }
    return t;
}

// Work out the result of an operation, unless it's in a list to run later
static tensor_t *tensor_start(tensor_t *t)
{
    if (t != NULL && !t->pending)
    {
        tensor_op_forward(t);
        if (!t->needs_grad)
        {
            // Nothing will go backwards through it, so forget how it was made.
            // It's like any other input, and could even become a parameter.
            t->op = OP_NONE;
            t->a = t->b = NULL;
        }
    }
    return t;
}

// Rows and columns of a tensor seen as a matrix: the last dimension is the
// columns, everything before it the rows
static uint32_t tensor_cols(tensor_t *t)
{
    return t->ndims ? t->dims[t->ndims - 1] : 1;
}

// b can be combined elementwise with a if its shape matches a's trailing
// dimensions: [3] with [4,3], or [4,3] with [4,3], or a scalar with anything
static bool tensor_broadcastable(tensor_t *a, tensor_t *b)
{
    if (b->ndims > a->ndims)
    {
        return false;
    }
    uint8_t offset = a->ndims - b->ndims;
    for (uint8_t i = 0; i < b->ndims; i++)
    {
        if (a->dims[offset + i] != b->dims[i])
        {
            return false;
        }
    }
    return true;
}

static tensor_t *tensor_binary(tensor_pool_t *pool, tensor_op_t op, tensor_t *a, tensor_t *b)
{
    if (a == NULL || b == NULL)
    {
        return NULL;
    }
    if (!tensor_broadcastable(a, b))
    {
        debug("tensor_binary: shapes don't match\n");
        return NULL;
    }
    return tensor_start(tensor_result(pool, op, a, b, a->ndims, a->dims));
}

static tensor_t *tensor_unary(tensor_pool_t *pool, tensor_op_t op, tensor_t *a)
{
    if (a == NULL)
    {
        return NULL;
    }
    return tensor_start(tensor_result(pool, op, a, NULL, a->ndims, a->dims));
}

///////////////////////////////////////////////////////////////////////////////
// FORWARD

tensor_t *tensor_add(tensor_pool_t *pool, tensor_t *a, tensor_t *b)
{
    return tensor_binary(pool, OP_ADD, a, b);
}

tensor_t *tensor_sub(tensor_pool_t *pool, tensor_t *a, tensor_t *b)
{
    return tensor_binary(pool, OP_SUB, a, b);
}

tensor_t *tensor_mul(tensor_pool_t *pool, tensor_t *a, tensor_t *b)
{
    return tensor_binary(pool, OP_MUL, a, b);
}

// The sizes of a matmul: batch times [n,k] x [k,m]. With a single matrix b,
// the matrices in a are stacked into one tall one, as each of its rows is
// multiplied by b separately anyway.
static void tensor_matmul_sizes(tensor_t *a, tensor_t *b, uint32_t *batch, uint32_t *n, uint32_t *k, uint32_t *m)
{
    *k = a->dims[a->ndims - 1];
    *m = b->dims[b->ndims - 1];
    *n = b->ndims == 2 ? a->nelems / *k : a->dims[a->ndims - 2];
    *batch = a->nelems / *k / *n;
}

// Sending work to the GPU and waiting for it takes about a tenth of a
// millisecond. By then the CPU has done a few million multiplications, so
// anything smaller than that isn't worth sending.
#define TENSOR_GPU_MIN (4 * 1024 * 1024)

// The GPU works on whole tiles of 32 x 32, so a smaller matrix is filled up with
// zeros, and some of the work is wasted. Each tile of the result is made by one
// group of threads, which is only a little faster than the CPU: it can afford to
// do twice the multiplications which are needed. Many groups run at once, so
// together they can afford more, up to about 64 times.
#define TENSOR_GPU_TILE 32
#define TENSOR_GPU_WASTE 2
#define TENSOR_GPU_WASTE_MAX 64

// Decide whether a batch of matrices is worth sending to the GPU. When operations
// are sent together, there's nothing to wait for, so it can be any size. But too
// much waste is never worth it.
static bool tensor_gpu_worth(uint32_t batch, uint32_t n, uint32_t k, uint32_t m)
{
    double needed = (double)batch * n * k * m;
    double groups = (double)batch * ((n - 1) / TENSOR_GPU_TILE + 1) * ((m - 1) / TENSOR_GPU_TILE + 1);
    double done = groups * ((k - 1) / TENSOR_GPU_TILE + 1) * TENSOR_GPU_TILE * TENSOR_GPU_TILE * TENSOR_GPU_TILE;
    if (metal_batching() && done <= TENSOR_GPU_MIN)
    {
        return true;
    }
    double waste = done / needed;
    return (metal_batching() || needed >= TENSOR_GPU_MIN) && waste <= TENSOR_GPU_WASTE * groups && waste <= TENSOR_GPU_WASTE_MAX;
}

// The same for operations which work along rows, where what matters is how many
// values there are. The CPU takes much longer over exp, which softmax and
// cross-entropy use, than over adding and multiplying, so those are worth
// sending sooner.
#define TENSOR_GPU_MIN_EXP (64 * 1024)
#define TENSOR_GPU_MIN_ROWS (256 * 1024)
static bool tensor_gpu_worth_rows(uint32_t n, uint32_t min)
{
    return metal_batching() || n >= min;
}

// To add up columns, the GPU has one team of threads for each. It's quick with
// many columns, but a few very long ones are quicker on the CPU.
#define TENSOR_GPU_MAX_REDUCE 8192
static bool tensor_gpu_worth_reduce(uint32_t n, uint32_t cols)
{
    return metal_batching() && n / cols <= TENSOR_GPU_MAX_REDUCE;
}

// Do something on the CPU. The GPU has to finish what it has been sent first, as
// it may be using the same memory. Every call to a cpu_ function which can be in
// a batch goes through this.
#define ON_CPU(call) (metal_wait(), (call))

// Multiply a batch of matrices, as cpu_matmul, on the GPU or the CPU
static void tensor_matmul_run(uint32_t batch, uint32_t n, uint32_t k, uint32_t m,
                              const float *a, bool ta, const float *b, bool tb, float *out, bool acc)
{
    if (tensor_gpu_worth(batch, n, k, m) && metal_matmul(batch, n, k, m, a, ta, b, tb, out, acc))
    {
        return;
    }
    for (size_t i = 0; i < batch; i++)
    {
        ON_CPU(cpu_matmul(n, k, m, a + i * n * k, ta, b + i * k * m, tb, out + i * n * m, acc));
    }
}

// The same for a single matrix b, which can be packed
static void tensor_matmul_run_single(uint32_t n, uint32_t k, uint32_t m, const float *a, const tensor_t *b, bool tb, float *out)
{
    if (!tensor_is_packed(b->dtype))
    {
        tensor_matmul_run(1, n, k, m, a, false, b->data, tb, out, false);
    }
    else if (!tensor_gpu_worth(1, n, k, m) || !metal_matmul_packed(n, k, m, a, b->dtype, b->packed, tb, out))
    {
        ON_CPU(cpu_matmul_packed(n, k, m, a, b->dtype, b->packed, tb, out));
    }
}

tensor_t *tensor_matmul(tensor_pool_t *pool, tensor_t *a, tensor_t *b)
{
    if (a == NULL || b == NULL)
    {
        return NULL;
    }
    bool ok = a->ndims >= 2 && b->ndims >= 2 && a->dims[a->ndims - 1] == b->dims[b->ndims - 2] &&
              (b->ndims == 2 || b->ndims == a->ndims);
    for (uint8_t i = 0; ok && i + 2 < b->ndims; i++)
    {
        ok = a->dims[i] == b->dims[i];
    }
    if (!ok)
    {
        debug("tensor_matmul: need [n,k] x [k,m], or batches of them\n");
        return NULL;
    }
    uint32_t batch, n, k, m, dims[TENSOR_MAX_DIMS];
    tensor_matmul_sizes(a, b, &batch, &n, &k, &m);
    memcpy(dims, a->dims, sizeof(dims));
    dims[a->ndims - 1] = m;
    return tensor_start(tensor_result(pool, OP_MATMUL, a, b, a->ndims, dims));
}

tensor_t *tensor_matmul_t(tensor_pool_t *pool, tensor_t *a, tensor_t *b)
{
    if (a == NULL || b == NULL)
    {
        return NULL;
    }
    if (a->ndims < 2 || b->ndims != 2 || a->dims[a->ndims - 1] != b->dims[1])
    {
        debug("tensor_matmul_t: need [n,k] and [m,k], or a batch for the first\n");
        return NULL;
    }
    uint32_t dims[TENSOR_MAX_DIMS];
    memcpy(dims, a->dims, sizeof(dims));
    dims[a->ndims - 1] = b->dims[0];
    return tensor_start(tensor_result(pool, OP_MATMUL_T, a, b, a->ndims, dims));
}

// Transpose x into out, where t is the result of tensor_transpose. Backwards,
// it's the same swap from t's shape to a's.
static void tensor_transpose_run(tensor_t *t, const uint32_t *dims, const void *x, void *out, bool acc)
{
    uint32_t i = t->swap[0], j = t->swap[1], outer = 1, middle = 1, inner = 1;
    for (uint32_t d = 0; d < t->ndims; d++)
    {
        if (d < i)
        {
            outer *= dims[d];
        }
        else if (d > i && d < j)
        {
            middle *= dims[d];
        }
        else if (d > j)
        {
            inner *= dims[d];
        }
    }
    if (!metal_batching() || !metal_transpose(outer, dims[i], middle, dims[j], inner, x, out, acc))
    {
        ON_CPU(cpu_transpose(outer, dims[i], middle, dims[j], inner, x, out, acc));
    }
}

tensor_t *tensor_transpose(tensor_pool_t *pool, tensor_t *a, uint8_t i, uint8_t j)
{
    if (a == NULL)
    {
        return NULL;
    }
    if (i >= a->ndims || j >= a->ndims || i == j)
    {
        debug("tensor_transpose: need two different dimensions of the tensor\n");
        return NULL;
    }
    uint32_t dims[TENSOR_MAX_DIMS];
    memcpy(dims, a->dims, sizeof(dims));
    dims[i] = a->dims[j];
    dims[j] = a->dims[i];
    // Values are only moved, so int32 is fine too. It never has a gradient, and
    // always runs straight away.
    bool ints = a->dtype == TENSOR_INT32;
    tensor_t *t = ints ? tensor_alloc(pool, TENSOR_INT32, a->ndims, dims)
                       : tensor_result(pool, OP_TRANSPOSE, a, NULL, a->ndims, dims);
    if (t != NULL)
    {
        t->swap[0] = i < j ? i : j;
        t->swap[1] = i < j ? j : i;
        if (ints)
        {
            tensor_transpose_run(t, a->dims, a->idata, t->idata, false);
            return t;
        }
    }
    return tensor_start(t);
}

tensor_t *tensor_gather(tensor_pool_t *pool, tensor_t *a, tensor_t *b)
{
    if (a == NULL || b == NULL)
    {
        return NULL;
    }
    if (a->ndims != 2 || b->dtype != TENSOR_INT32 || b->ndims == TENSOR_MAX_DIMS)
    {
        debug("tensor_gather: need a [rows, cols] matrix and int32 indices\n");
        return NULL;
    }
    for (uint32_t i = 0; i < b->nelems; i++)
    {
        if (b->idata[i] < 0 || (uint32_t)b->idata[i] >= a->dims[0])
        {
            debug("tensor_gather: index %d out of range\n", b->idata[i]);
            return NULL;
        }
    }
    uint32_t dims[TENSOR_MAX_DIMS];
    for (uint8_t i = 0; i < b->ndims; i++)
    {
        dims[i] = b->dims[i];
    }
    dims[b->ndims] = a->dims[1];
    return tensor_start(tensor_result(pool, OP_GATHER, a, b, b->ndims + 1, dims));
}

tensor_t *tensor_unfold(tensor_pool_t *pool, tensor_t *x, uint32_t size)
{
    if (x == NULL)
    {
        return NULL;
    }
    if (x->ndims != 4 || size % 2 == 0 || size > UINT16_MAX)
    {
        debug("tensor_unfold: need an image [batch, rows, cols, channels] and an odd size\n");
        return NULL;
    }
    uint64_t patches = (uint64_t)x->dims[0] * x->dims[1] * x->dims[2];
    uint64_t values = (uint64_t)size * size * x->dims[3];
    if (patches > UINT32_MAX || values > UINT32_MAX)
    {
        debug("tensor_unfold: too large\n");
        return NULL;
    }
    tensor_t *t = tensor_result(pool, OP_UNFOLD, x, NULL, 2, (uint32_t[]){(uint32_t)patches, (uint32_t)values});
    if (t != NULL)
    {
        t->size = size;
    }
    return tensor_start(t);
}

// There's no OP_CONV2D: it's made from other operations, so backprop already
// knows what to do. With one patch per row and one filter per column, a matrix
// multiply works out every patch times every filter.
tensor_t *tensor_conv2d(tensor_pool_t *pool, tensor_t *x, tensor_t *w)
{
    if (x == NULL || w == NULL)
    {
        return NULL;
    }
    if (x->ndims != 4 || w->ndims != 4 || w->dims[0] != w->dims[1] || w->dims[2] != x->dims[3])
    {
        debug("tensor_conv2d: need [batch, rows, cols, in] and [size, size, in, out]\n");
        return NULL;
    }
    uint32_t size = w->dims[0], out = w->dims[3];
    tensor_t *patches = tensor_unfold(pool, x, size);
    tensor_t *filters = tensor_reshape(pool, w, (uint32_t[]){size * size * w->dims[2], out, 0});
    tensor_t *y = tensor_matmul(pool, patches, filters);
    return tensor_reshape(pool, y, (uint32_t[]){x->dims[0], x->dims[1], x->dims[2], out, 0});
}

tensor_t *tensor_maxpool2d(tensor_pool_t *pool, tensor_t *x, uint32_t size)
{
    if (x == NULL)
    {
        return NULL;
    }
    if (x->ndims != 4 || size == 0 || size > x->dims[1] || size > x->dims[2])
    {
        debug("tensor_maxpool2d: need an image [batch, rows, cols, channels] at least as big as size\n");
        return NULL;
    }
    uint32_t dims[] = {x->dims[0], x->dims[1] / size, x->dims[2] / size, x->dims[3]};
    tensor_t *t = tensor_result(pool, OP_MAXPOOL2D, x, NULL, 4, dims);
    if (t != NULL)
    {
        t->size = size;
    }
    return tensor_start(t);
}

tensor_t *tensor_tanh(tensor_pool_t *pool, tensor_t *a)
{
    return tensor_unary(pool, OP_TANH, a);
}

tensor_t *tensor_sigmoid(tensor_pool_t *pool, tensor_t *a)
{
    return tensor_unary(pool, OP_SIGMOID, a);
}

tensor_t *tensor_relu(tensor_pool_t *pool, tensor_t *a)
{
    return tensor_unary(pool, OP_RELU, a);
}

tensor_t *tensor_gelu(tensor_pool_t *pool, tensor_t *a)
{
    return tensor_unary(pool, OP_GELU, a);
}

tensor_t *tensor_silu(tensor_pool_t *pool, tensor_t *a)
{
    return tensor_unary(pool, OP_SILU, a);
}

// There's no OP_DROPOUT: it's a multiplication by a mask of random values, so
// backprop already knows what to do. Dropped elements get no gradient.
tensor_t *tensor_dropout(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_t *a, float p)
{
    assert(rng);
    if (a == NULL)
    {
        return NULL;
    }
    if (!(p >= 0 && p < 1))
    {
        debug("tensor_dropout: p must be at least 0 and less than 1\n");
        return NULL;
    }
    tensor_t *mask = tensor_alloc(pool, TENSOR_FLOAT32, a->ndims, a->dims);
    if (mask == NULL)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < mask->nelems; i++)
    {
        mask->data[i] = tensor_math_rand_float64(rng) < p ? 0.0f : 1.0f / (1.0f - p);
    }
    return tensor_mul(pool, a, mask);
}

tensor_t *tensor_sum(tensor_pool_t *pool, tensor_t *a)
{
    if (a == NULL)
    {
        return NULL;
    }
    return tensor_start(tensor_result(pool, OP_SUM, a, NULL, 0, NULL));
}

tensor_t *tensor_mean(tensor_pool_t *pool, tensor_t *a)
{
    if (a == NULL)
    {
        return NULL;
    }
    return tensor_start(tensor_result(pool, OP_MEAN, a, NULL, 0, NULL));
}

tensor_t *tensor_mse(tensor_pool_t *pool, tensor_t *y, tensor_t *target)
{
    if (y == NULL || target == NULL)
    {
        return NULL;
    }
    if (y->ndims != target->ndims || !tensor_broadcastable(y, target))
    {
        debug("tensor_mse: shapes don't match\n");
        return NULL;
    }
    return tensor_start(tensor_result(pool, OP_MSE, y, target, 0, NULL));
}

tensor_t *tensor_softmax(tensor_pool_t *pool, tensor_t *logits)
{
    if (logits == NULL)
    {
        return NULL;
    }
    return tensor_start(tensor_result(pool, OP_SOFTMAX, logits, NULL, logits->ndims, logits->dims));
}

tensor_t *tensor_layernorm(tensor_pool_t *pool, tensor_t *a)
{
    if (a == NULL)
    {
        return NULL;
    }
    return tensor_start(tensor_result(pool, OP_LAYERNORM, a, NULL, a->ndims, a->dims));
}

tensor_t *tensor_rmsnorm(tensor_pool_t *pool, tensor_t *a, float epsilon)
{
    if (a == NULL)
    {
        return NULL;
    }
    if (!(epsilon > 0))
    {
        debug("tensor_rmsnorm: epsilon must be more than 0\n");
        return NULL;
    }
    tensor_t *t = tensor_result(pool, OP_RMSNORM, a, NULL, a->ndims, a->dims);
    if (t != NULL)
    {
        t->epsilon = epsilon;
    }
    return tensor_start(t);
}

tensor_t *tensor_turns(tensor_pool_t *pool, uint32_t before, uint32_t n, uint32_t size, float base)
{
    if (n == 0 || size == 0 || size % 2 != 0 || !(base > 0))
    {
        debug("tensor_turns: need at least one position, an even size, and a base more than 0\n");
        return NULL;
    }
    tensor_t *t = tensor_alloc(pool, TENSOR_FLOAT32, 2, (uint32_t[]){n, size});
    for (uint32_t j = 0; t != NULL && j < size; j += 2)
    {
        // How far this pair turns for each position. The angles get large, so they're
        // worked out as doubles.
        const double speed = pow(base, -(double)j / size);
        for (uint32_t i = 0; i < n; i++)
        {
            t->data[(size_t)i * size + j] = (float)cos(((double)before + i) * speed);
            t->data[(size_t)i * size + j + 1] = (float)sin(((double)before + i) * speed);
        }
    }
    return t;
}

tensor_t *tensor_rotate(tensor_pool_t *pool, tensor_t *a, tensor_t *turns)
{
    if (a == NULL || turns == NULL)
    {
        return NULL;
    }
    if (turns->ndims != 2 || turns->dims[1] % 2 != 0 || turns->needs_grad || !tensor_broadcastable(a, turns))
    {
        debug("tensor_rotate: need [..., n, size], and [n, size] from tensor_turns\n");
        return NULL;
    }
    return tensor_start(tensor_result(pool, OP_ROTATE, a, turns, a->ndims, a->dims));
}

tensor_t *tensor_cross_entropy(tensor_pool_t *pool, tensor_t *logits, tensor_t *labels)
{
    if (logits == NULL || labels == NULL)
    {
        return NULL;
    }
    if (logits->ndims != 2 || labels->dtype != TENSOR_INT32 || labels->ndims != 1 || labels->dims[0] != logits->dims[0])
    {
        debug("tensor_cross_entropy: need logits [batch, classes] and int32 labels [batch]\n");
        return NULL;
    }
    uint32_t cols = logits->dims[1];
    for (uint32_t i = 0; i < labels->nelems; i++)
    {
        if (labels->idata[i] != TENSOR_IGNORE && (labels->idata[i] < 0 || (uint32_t)labels->idata[i] >= cols))
        {
            debug("tensor_cross_entropy: label %d out of range\n", labels->idata[i]);
            return NULL;
        }
    }
    return tensor_start(tensor_result(pool, OP_CROSS_ENTROPY, logits, labels, 0, NULL));
}

tensor_t *tensor_log_chance(tensor_pool_t *pool, tensor_t *logits, tensor_t *labels)
{
    // The cross-entropy is a mean, and of -log(p)
    tensor_t *mean = tensor_cross_entropy(pool, logits, labels);
    if (mean == NULL)
    {
        return NULL;
    }
    float n = 0;
    for (uint32_t i = 0; i < labels->nelems; i++)
    {
        n += labels->idata[i] != TENSOR_IGNORE;
    }
    return tensor_mul(pool, mean, tensor_create(pool, (uint32_t[]){0}, &(float){-n}));
}

tensor_t *tensor_prefer(tensor_pool_t *pool, tensor_t *better, tensor_t *worse, float before, float beta)
{
    if (better == NULL || worse == NULL)
    {
        return NULL;
    }
    if (better->nelems != 1 || worse->nelems != 1)
    {
        debug("tensor_prefer: need one value for each answer\n");
        return NULL;
    }
    if (!(beta > 0) || !isfinite(beta) || !isfinite(before))
    {
        debug("tensor_prefer: beta must be more than 0, and before a number\n");
        return NULL;
    }

    // sigmoid(x) is the softmax of the two scores x and 0, so this is choosing between
    // two classes. Taking the log inside the cross-entropy is safe for any x, where
    // sigmoid can round to zero.
    const uint32_t one[] = {1, 1, 0};
    tensor_t *gain = tensor_sub(pool, tensor_reshape(pool, better, one), tensor_reshape(pool, worse, one));
    gain = tensor_sub(pool, gain, tensor_create(pool, one, &before));
    tensor_t *scores = tensor_matmul(pool, gain, tensor_create(pool, (uint32_t[]){1, 2, 0}, (float[]){beta, 0}));
    return tensor_cross_entropy(pool, scores, tensor_create_int32(pool, (uint32_t[]){1, 0}, (int32_t[]){0}));
}

tensor_t *tensor_argmax(tensor_pool_t *pool, tensor_t *a)
{
    if (a == NULL)
    {
        return NULL;
    }
    if (a->dtype != TENSOR_FLOAT32 || a->ndims != 2)
    {
        debug("tensor_argmax: need a float32 [rows, cols] matrix\n");
        return NULL;
    }
    if (a->data == NULL)
    {
        debug("tensor_argmax: the matrix has no values: see tensor_run\n");
        return NULL;
    }
    tensor_t *t = tensor_alloc(pool, TENSOR_INT32, 1, a->dims);
    if (t != NULL)
    {
        cpu_argmax(a->dims[0], a->dims[1], a->data, t->idata);
    }
    return t;
}

tensor_t *tensor_sample(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_t *logits, float temperature)
{
    assert(rng);
    if (logits == NULL)
    {
        return NULL;
    }
    if (logits->dtype != TENSOR_FLOAT32 || logits->ndims != 2 || !(temperature >= 0))
    {
        debug("tensor_sample: need float32 [rows, cols] logits, and a temperature of at least 0\n");
        return NULL;
    }
    if (temperature == 0)
    {
        return tensor_argmax(pool, logits);
    }
    if (logits->data == NULL)
    {
        debug("tensor_sample: the logits have no values: see tensor_run\n");
        return NULL;
    }
    tensor_t *scaled = tensor_alloc(pool, TENSOR_FLOAT32, 2, logits->dims);
    if (scaled == NULL)
    {
        return NULL;
    }

    // Divide by the temperature. A tiny one could overflow, so first subtract
    // each row's largest logit, which softmax ignores. Then the largest is 0
    // and the rest are negative. exp(-1000) is already zero, so stop there.
    uint32_t cols = logits->dims[1];
    for (uint32_t i = 0; i < logits->nelems; i += cols)
    {
        const float *row = logits->data + i;
        float max = row[0];
        for (uint32_t j = 1; j < cols; j++)
        {
            max = row[j] > max ? row[j] : max;
        }
        for (uint32_t j = 0; j < cols; j++)
        {
            double z = ((double)row[j] - max) / temperature;
            scaled->data[i + j] = z < -1000 ? -1000 : (float)z;
        }
    }
    uint32_t lazy = tensor_pool_lazy(pool, 0); // It's needed now
    tensor_t *p = tensor_softmax(pool, scaled);
    tensor_pool_lazy(pool, lazy);
    tensor_t *t = p ? tensor_alloc(pool, TENSOR_INT32, 1, logits->dims) : NULL;
    if (t == NULL)
    {
        return NULL;
    }

    // Imagine each row's probabilities laid end to end, from 0 to 1. Pick a
    // point at random, and see whose it is.
    for (uint32_t i = 0; i < p->dims[0]; i++)
    {
        const float *row = p->data + (size_t)i * cols;
        double left = tensor_math_rand_float64(rng);
        uint32_t j = 0, last = 0;
        while (j < cols && left >= row[j])
        {
            last = row[j] > 0 ? j : last;
            left -= row[j++];
        }

        // They can add up to a little less than 1. Past the end, it's the last one which
        // has any chance.
        t->idata[i] = (int32_t)(j < cols ? j : last);
    }
    return t;
}

// Move the score at i down a heap of n, until it's at least as large as both of those
// below it. heap has the indexes of the scores. The largest is always heap[0].
static void heap_down(const float *scores, uint32_t *heap, uint32_t n, uint32_t i)
{
    while (2 * i + 1 < n)
    {
        uint32_t next = 2 * i + 1;
        if (next + 1 < n && scores[heap[next + 1]] > scores[heap[next]])
        {
            next++;
        }
        if (scores[heap[i]] >= scores[heap[next]])
        {
            return;
        }
        uint32_t other = heap[i];
        heap[i] = heap[next];
        heap[next] = other;
        i = next;
    }
}

// Keep only the likeliest scores, and set the rest to -INFINITY. There are few to keep
// of many, so it takes the largest from a heap until it has enough, in place of sorting
// them all.
static bool keep_likeliest(tensor_pool_t *pool, float *scores, uint32_t n, const tensor_pick_t *pick)
{
    uint32_t *heap = tensor_pool_alloc(pool, n * sizeof(uint32_t), NULL);
    float *kept = tensor_pool_alloc(pool, n * sizeof(float), NULL);
    double *chance = tensor_pool_alloc(pool, n * sizeof(double), NULL);
    if (heap == NULL || kept == NULL || chance == NULL)
    {
        return false;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        heap[i] = i;
        kept[i] = -INFINITY;
    }
    for (uint32_t i = n / 2; i > 0; i--)
    {
        heap_down(scores, heap, n, i - 1);
    }

    // The softmax, without dividing by the total. Subtracting the largest score first
    // keeps exp from overflowing.
    const float max = scores[heap[0]];
    double total = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        chance[i] = exp(((double)scores[i] - max) / pick->temperature);
        total += chance[i];
    }

    // Take the largest, and put it where the end of the heap was. So afterwards, the
    // likeliest is at n - 1, the next at n - 2, and so on.
    const uint32_t most = pick->top_k > 0 && pick->top_k < n ? pick->top_k : n;
    uint32_t count = 0;
    double sum = 0;
    while (count < most && (most < n || pick->top_p == 0 || sum < pick->top_p * total))
    {
        uint32_t taken = heap[0], left = n - ++count;
        heap[0] = heap[left];
        heap[left] = taken;
        heap_down(scores, heap, left, 0);
        sum += chance[taken];
    }

    // With both, top_p is a part of what top_k left
    total = sum;
    sum = 0;
    for (uint32_t i = 0; i < count && (most == n || pick->top_p == 0 || i == 0 || sum < pick->top_p * total); i++)
    {
        uint32_t taken = heap[n - 1 - i];
        kept[taken] = scores[taken];
        sum += chance[taken];
    }
    memcpy(scores, kept, n * sizeof(float));
    return true;
}

int32_t tensor_pick(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_t *logits, const tensor_pick_t *pick, const int32_t *tokens, uint32_t n)
{
    const tensor_pick_t likeliest = {0};
    pick = pick ? pick : &likeliest;
    if (logits == NULL)
    {
        return -1;
    }
    if (logits->dtype != TENSOR_FLOAT32 || logits->ndims != 2 || logits->dims[0] != 1 || logits->data == NULL)
    {
        debug("tensor_pick: need float32 [1, classes] logits, with values\n");
        return -1;
    }
    if (!(pick->temperature >= 0) || !isfinite(pick->temperature) || !(pick->repeat >= 0) || !isfinite(pick->repeat) || !(pick->top_p >= 0 && pick->top_p <= 1))
    {
        debug("tensor_pick: temperature and repeat can't be negative or infinite, and top_p is from 0 to 1\n");
        return -1;
    }
    const uint32_t cols = logits->dims[1];
    tensor_t *copy = tensor_create(pool, logits->dims, logits->data);
    if (copy == NULL)
    {
        return -1;
    }
    float *scores = copy->data;
    if (pick->allowed != NULL)
    {
        for (uint32_t i = 0; i < cols; i++)
        {
            if (!pick->allowed(pick->data, (int32_t)i))
            {
                scores[i] = -INFINITY;
            }
        }
    }
    if (pick->repeat > 0)
    {
        // A score is the log of a chance, apart from a constant, so this divides the
        // chance. Each token is only counted once, however often it's there.
        const uint32_t from = n > TENSOR_PICK_RECENT ? n - TENSOR_PICK_RECENT : 0;
        const float less = logf(pick->repeat);
        for (uint32_t i = from; i < n; i++)
        {
            bool seen = tokens[i] < 0 || (uint32_t)tokens[i] >= cols;
            for (uint32_t j = from; !seen && j < i; j++)
            {
                seen = tokens[j] == tokens[i];
            }
            if (!seen)
            {
                scores[tokens[i]] -= less;
            }
        }
    }

    // A score of -INFINITY has no chance, whether it was there before or it's from allowed
    bool any = false;
    for (uint32_t i = 0; i < cols; i++)
    {
        if (isnan(scores[i]) || scores[i] == INFINITY)
        {
            debug("tensor_pick: token %u has a score which isn't a number, or is infinite\n", i);
            return -1;
        }
        any = any || scores[i] > -INFINITY;
    }
    if (!any)
    {
        debug("tensor_pick: no token can be picked\n");
        return -1;
    }

    // At zero it's the likeliest, which these would keep anyway
    if (pick->temperature > 0 && (pick->top_k > 0 || pick->top_p > 0) && !keep_likeliest(pool, scores, cols, pick))
    {
        return -1;
    }
    tensor_t *t = tensor_sample(pool, rng, copy, pick->temperature);
    if (t != NULL && pick->picked != NULL)
    {
        pick->picked(pick->data, t->idata[0]);
    }
    return t ? t->idata[0] : -1;
}

///////////////////////////////////////////////////////////////////////////////
// RUNNING
//
// The inputs have values by now, and there's room for the result's

void tensor_op_forward(tensor_t *t)
{
    tensor_t *a = t->a, *b = t->b;
    uint32_t n = t->nelems;

    switch (t->op)
    {
    case OP_ADD:
        if (!metal_batching() || !metal_add(n, a->data, 1, b->nelems, b->data, t->data))
        {
            ON_CPU(cpu_add(n, a->data, b->nelems, b->data, t->data));
        }
        break;
    case OP_SUB:
        if (!metal_batching() || !metal_add(n, a->data, -1, b->nelems, b->data, t->data))
        {
            ON_CPU(cpu_sub(n, a->data, b->nelems, b->data, t->data));
        }
        break;
    case OP_MUL:
        if (!metal_batching() || !metal_mul(n, a->data, b->nelems, b->data, t->data))
        {
            ON_CPU(cpu_mul(n, a->data, b->nelems, b->data, t->data));
        }
        break;
    case OP_MATMUL:
    {
        uint32_t batch, rows, k, cols;
        tensor_matmul_sizes(a, b, &batch, &rows, &k, &cols);
        if (b->ndims == 2)
        {
            tensor_matmul_run_single(rows, k, cols, a->data, b, false, t->data);
            break;
        }
        tensor_matmul_run(batch, rows, k, cols, a->data, false, b->data, false, t->data, false);
        break;
    }
    case OP_MATMUL_T:
        tensor_matmul_run_single(a->nelems / b->dims[1], b->dims[1], b->dims[0], a->data, b, true, t->data);
        break;
    case OP_TANH:
        ON_CPU(cpu_tanh(n, a->data, t->data));
        break;
    case OP_SIGMOID:
        ON_CPU(cpu_sigmoid(n, a->data, t->data));
        break;
    case OP_RELU:
        if (!metal_batching() || !metal_relu(n, a->data, t->data))
        {
            ON_CPU(cpu_relu(n, a->data, t->data));
        }
        break;
    case OP_GELU:
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_EXP) || !metal_gelu(n, a->data, t->data))
        {
            ON_CPU(cpu_gelu(n, a->data, t->data));
        }
        break;
    case OP_SILU:
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_EXP) || !metal_silu(n, a->data, t->data))
        {
            ON_CPU(cpu_silu(n, a->data, t->data));
        }
        break;
    case OP_SUM:
        ON_CPU(t->data[0] = cpu_sum(a->nelems, a->data));
        break;
    case OP_MEAN:
        ON_CPU(t->data[0] = cpu_sum(a->nelems, a->data) / a->nelems);
        break;
    case OP_MSE:
        ON_CPU(t->data[0] = cpu_mse(a->nelems, a->data, b->data));
        break;
    case OP_SOFTMAX:
    {
        uint32_t cols = tensor_cols(t);
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_EXP) || !metal_softmax(n / cols, cols, a->data, t->data))
        {
            ON_CPU(cpu_softmax(n / cols, cols, a->data, t->data));
        }
        break;
    }
    case OP_LAYERNORM:
    {
        uint32_t cols = tensor_cols(t);
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_ROWS) || !metal_layernorm(n / cols, cols, a->data, t->data))
        {
            ON_CPU(cpu_layernorm(n / cols, cols, a->data, t->data));
        }
        break;
    }
    case OP_RMSNORM:
    {
        uint32_t cols = tensor_cols(t);
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_ROWS) || !metal_rmsnorm(n / cols, cols, t->epsilon, a->data, t->data))
        {
            ON_CPU(cpu_rmsnorm(n / cols, cols, t->epsilon, a->data, t->data));
        }
        break;
    }
    case OP_ROTATE:
        if (!metal_batching() || !metal_rotate(n, a->data, b->nelems, b->data, t->data))
        {
            ON_CPU(cpu_rotate(n, a->data, b->nelems, b->data, t->data));
        }
        break;
    case OP_CROSS_ENTROPY:
    {
        uint32_t rows = a->dims[0], cols = a->dims[1];
        if (!tensor_gpu_worth_rows(a->nelems, TENSOR_GPU_MIN_EXP) || !metal_cross_entropy(rows, cols, a->data, b->idata, t->data))
        {
            ON_CPU(t->data[0] = cpu_cross_entropy(rows, cols, a->data, b->idata));
        }
        break;
    }
    case OP_TRANSPOSE:
        tensor_transpose_run(t, a->dims, a->data, t->data, false);
        break;
    case OP_GATHER:
        if (tensor_is_packed(a->dtype))
        {
            ON_CPU(cpu_gather_packed(b->nelems, a->dims[1], a->dtype, a->packed, b->idata, t->data));
            break;
        }
        ON_CPU(cpu_gather(b->nelems, a->dims[1], a->data, b->idata, t->data));
        break;
    case OP_UNFOLD:
        ON_CPU(cpu_unfold(a->dims[0], a->dims[1], a->dims[2], a->dims[3], t->size, a->data, t->data));
        break;
    case OP_MAXPOOL2D:
        ON_CPU(cpu_maxpool2d(a->dims[0], a->dims[1], a->dims[2], a->dims[3], t->size, a->data, t->data));
        break;
    case OP_VIEW: // It shares a's values
    case OP_NONE:
        break;
    }
}

///////////////////////////////////////////////////////////////////////////////
// BACKWARD
//
// g is d(loss)/d(t). Each case adds d(loss)/d(input) into the input's grad,
// skipping inputs that don't take part in backprop (grad is NULL).

// Add a gradient to an input's. If the input was broadcast, it was used once for
// each repeat, so its gradient is the sum over those.
static void tensor_add_grad(uint32_t n, float scale, const float *g, uint32_t nb, float *out)
{
    if (nb == n)
    {
        if (!metal_batching() || !metal_axpy_acc(n, scale, g, out))
        {
            ON_CPU(cpu_axpy_acc(n, scale, g, out));
        }
    }
    else if (!tensor_gpu_worth_reduce(n, nb) || !metal_reduce_acc(n, scale, g, nb, out))
    {
        ON_CPU(cpu_reduce_acc(n, scale, g, nb, out));
    }
}

void tensor_fill(uint32_t n, float value, float *out)
{
    if (metal_batching() && metal_fill(n, value, out))
    {
        return;
    }
    metal_wait();
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] = value;
    }
}

bool tensor_op_has_kernel(const tensor_t *t)
{
    switch (t->op)
    {
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_MATMUL:
    case OP_MATMUL_T:
    case OP_RELU:
    case OP_GELU:
    case OP_SILU:
    case OP_SOFTMAX:
    case OP_CROSS_ENTROPY:
    case OP_TRANSPOSE:
    case OP_LAYERNORM:
    case OP_RMSNORM:
    case OP_ROTATE:
    case OP_VIEW: // There's nothing to do
        return true;
    default:
        return false;
    }
}

double tensor_op_work(const tensor_t *t)
{
    // Multiplying matrices is nearly all of the work in a large network
    bool matmul = t->op == OP_MATMUL || t->op == OP_MATMUL_T;
    return matmul ? (double)t->a->nelems * t->dims[t->ndims - 1] : 0;
}

bool tensor_list_worth(double work, uint32_t waits)
{
    return work >= TENSOR_GPU_MIN * (1.0 + waits);
}

void tensor_op_backward(tensor_t *t)
{
    tensor_t *a = t->a, *b = t->b;
    const float *g = t->grad;
    uint32_t n = t->nelems;

    // An input can have gradients which are only there to be read, if it was kept
    // from an earlier list. So check needs_grad, not whether there's a grad.
    switch (t->op)
    {
    case OP_ADD:
        // t = a + b, so dt/da = 1 and dt/db = 1. A broadcast b was used once
        // per repeat, so its gradient sums over the repeats.
        if (a->needs_grad)
            tensor_add_grad(n, 1, g, n, a->grad);
        if (b->needs_grad)
            tensor_add_grad(n, 1, g, b->nelems, b->grad);
        break;

    case OP_SUB:
        // t = a - b, so dt/da = 1 and dt/db = -1
        if (a->needs_grad)
            tensor_add_grad(n, 1, g, n, a->grad);
        if (b->needs_grad)
            tensor_add_grad(n, -1, g, b->nelems, b->grad);
        break;

    case OP_MUL:
        // t = a * b, so dt/da = b and dt/db = a
        if (a->needs_grad && (!metal_batching() || !metal_mul_acc(n, g, b->nelems, b->data, a->grad)))
            ON_CPU(cpu_mul_acc(n, g, b->nelems, b->data, a->grad));
        if (b->needs_grad && (!tensor_gpu_worth_reduce(n, b->nelems) || !metal_mul_reduce_acc(n, g, a->data, b->nelems, b->grad)))
            ON_CPU(cpu_mul_reduce_acc(n, g, a->data, b->nelems, b->grad));
        break;

    case OP_MATMUL:
    {
        // t [n,m] = a [n,k] x b [k,m]. Each a[i][p] meets every b[p][j] in
        // row i of t, which works out as:
        //   d(loss)/d(a) = g x transpose(b)    [n,m] x [m,k] = [n,k]
        //   d(loss)/d(b) = transpose(a) x g    [k,n] x [n,m] = [k,m]
        // In a batch, that happens separately for each pair of matrices.
        uint32_t batch, rows, k, cols;
        tensor_matmul_sizes(a, b, &batch, &rows, &k, &cols);
        if (a->needs_grad)
            tensor_matmul_run(batch, rows, cols, k, g, false, b->data, true, a->grad, true);
        if (b->needs_grad)
            tensor_matmul_run(batch, k, rows, cols, a->data, true, g, false, b->grad, true);
        break;
    }

    case OP_MATMUL_T:
    {
        // t [n,m] = a [n,k] x transpose(b [m,k]), so it's the same, with b turned
        // around:
        //   d(loss)/d(a) = g x b               [n,m] x [m,k] = [n,k]
        //   d(loss)/d(b) = transpose(g) x a    [m,n] x [n,k] = [m,k]
        uint32_t k = b->dims[1], cols = b->dims[0], rows = a->nelems / k;
        if (a->needs_grad)
            tensor_matmul_run(1, rows, cols, k, g, false, b->data, false, a->grad, true);
        if (b->needs_grad)
            tensor_matmul_run(1, cols, rows, k, g, true, a->data, false, b->grad, true);
        break;
    }

    case OP_TANH:
        ON_CPU(cpu_tanh_backward_acc(n, t->data, g, a->grad));
        break;

    case OP_SIGMOID:
        ON_CPU(cpu_sigmoid_backward_acc(n, t->data, g, a->grad));
        break;

    case OP_RELU:
        if (!metal_batching() || !metal_relu_backward_acc(n, a->data, g, a->grad))
        {
            ON_CPU(cpu_relu_backward_acc(n, a->data, g, a->grad));
        }
        break;

    case OP_GELU:
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_EXP) || !metal_gelu_backward_acc(n, a->data, g, a->grad))
        {
            ON_CPU(cpu_gelu_backward_acc(n, a->data, g, a->grad));
        }
        break;

    case OP_SILU:
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_EXP) || !metal_silu_backward_acc(n, a->data, g, a->grad))
        {
            ON_CPU(cpu_silu_backward_acc(n, a->data, g, a->grad));
        }
        break;

    case OP_SUM:
        // t = a[0] + a[1] + ..., so dt/da[i] = 1 for every i
        ON_CPU(cpu_fill_acc(a->nelems, g[0], a->grad));
        break;

    case OP_MEAN:
        // t = (a[0] + a[1] + ...) / N, so dt/da[i] = 1/N
        ON_CPU(cpu_fill_acc(a->nelems, g[0] / a->nelems, a->grad));
        break;

    case OP_MSE:
    {
        // t = (1/N) * sum of (a[i] - b[i])^2, so
        //   dt/da[i] =  2 (a[i] - b[i]) / N
        //   dt/db[i] = -2 (a[i] - b[i]) / N
        float scale = ON_CPU(2.0f * g[0] / a->nelems);
        if (a->needs_grad)
            ON_CPU(cpu_diff_acc(a->nelems, scale, a->data, b->data, a->grad));
        if (b->needs_grad)
            ON_CPU(cpu_diff_acc(a->nelems, -scale, a->data, b->data, b->grad));
        break;
    }

    case OP_SOFTMAX:
    {
        // Each output depends on every score in its row, so the local
        // derivative is a matrix: dp[i]/dz[j] = p[i] * (1 if i == j else 0 - p[j]).
        // Multiplying g through it gives p * (g - sum(g * p)), row by row.
        uint32_t cols = tensor_cols(t);
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_ROWS) || !metal_softmax_backward_acc(n / cols, cols, t->data, g, a->grad))
        {
            ON_CPU(cpu_softmax_backward_acc(n / cols, cols, t->data, g, a->grad));
        }
        break;
    }

    case OP_CROSS_ENTROPY:
    {
        // Softmax then -log(p[label]), averaged over the rows. Each part has a
        // messy derivative, but together they cancel down to
        //   d(loss)/d(logits) = (softmax(logits) - onehot(label)) / rows
        // where rows leaves out those which were ignored. The labels are int32
        // data, with no gradient.
        uint32_t rows = a->dims[0], cols = a->dims[1];
        if (!tensor_gpu_worth_rows(a->nelems, TENSOR_GPU_MIN_EXP) || !metal_cross_entropy_backward_acc(rows, cols, a->data, b->idata, g, a->grad))
        {
            ON_CPU(cpu_cross_entropy_backward_acc(rows, cols, a->data, b->idata, g[0], a->grad));
        }
        break;
    }

    case OP_LAYERNORM:
    {
        // y = (x - mean) / s, where the mean and s both depend on every x in
        // the row, which is where the two subtractions come from:
        //   d(loss)/dx[i] = (g[i] - mean(g) - y[i] * mean(g * y)) / s
        uint32_t cols = tensor_cols(t);
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_ROWS) || !metal_layernorm_backward_acc(n / cols, cols, a->data, t->data, g, a->grad))
        {
            ON_CPU(cpu_layernorm_backward_acc(n / cols, cols, a->data, t->data, g, a->grad));
        }
        break;
    }

    case OP_RMSNORM:
    {
        // y = x / s, where s depends on every x in the row. It's the same as for
        // OP_LAYERNORM, without the mean:
        //   d(loss)/dx[i] = (g[i] - y[i] * mean(g * y)) / s
        uint32_t cols = tensor_cols(t);
        if (!tensor_gpu_worth_rows(n, TENSOR_GPU_MIN_ROWS) || !metal_rmsnorm_backward_acc(n / cols, cols, t->epsilon, a->data, t->data, g, a->grad))
        {
            ON_CPU(cpu_rmsnorm_backward_acc(n / cols, cols, t->epsilon, a->data, t->data, g, a->grad));
        }
        break;
    }

    case OP_ROTATE:
        // Turn the gradients back again, by the same angles
        if (!metal_batching() || !metal_rotate_backward_acc(n, g, b->nelems, b->data, a->grad))
        {
            ON_CPU(cpu_rotate_backward_acc(n, g, b->nelems, b->data, a->grad));
        }
        break;

    case OP_TRANSPOSE:
        // Each value of t is a copy of one of a's, so its gradient goes back
        // to where it came from: the same swap again
        tensor_transpose_run(t, t->dims, g, a->grad, true);
        break;

    case OP_GATHER:
        // Each row of t is a copy of a row of a. A row looked up several times
        // gets the sum of their gradients, and one never looked up gets none.
        ON_CPU(cpu_gather_backward_acc(b->nelems, a->dims[1], b->idata, g, a->grad));
        break;

    case OP_UNFOLD:
        // Each value of t is a copy of one pixel. Overlapping patches copy the
        // same pixel several times, so its gradient is the sum of theirs.
        ON_CPU(cpu_unfold_backward_acc(a->dims[0], a->dims[1], a->dims[2], a->dims[3], t->size, g, a->grad));
        break;

    case OP_MAXPOOL2D:
        // Only the largest value in each block affected the result, so it gets
        // all of the gradient
        ON_CPU(cpu_maxpool2d_backward_acc(a->dims[0], a->dims[1], a->dims[2], a->dims[3], t->size, a->data, g, a->grad));
        break;

    case OP_VIEW:
        // The view's grad is part of a's grad, so whatever used the view has
        // already added its contribution there
        break;

    case OP_NONE:
        break;
    }
}

// Keep this the same as tensor_op_backward. A value which is missing here could
// be overwritten before it's read.
void tensor_op_backward_reads(const tensor_t *t, bool *self, bool *a, bool *b)
{
    *self = *a = *b = false;
    switch (t->op)
    {
    case OP_MUL:
    case OP_MATMUL:
    case OP_MATMUL_T:
        // The gradient of one needs the values of the other
        *a = t->b->needs_grad;
        *b = t->a->needs_grad;
        break;
    case OP_TANH:
    case OP_SIGMOID:
    case OP_SOFTMAX:
        *self = true;
        break;
    case OP_LAYERNORM:
    case OP_RMSNORM:
        *self = *a = true;
        break;
    case OP_RELU:
    case OP_GELU:
    case OP_SILU:
    case OP_MAXPOOL2D:
        *a = true;
        break;
    case OP_MSE:
    case OP_CROSS_ENTROPY:
        *a = *b = true;
        break;
    case OP_GATHER:
    case OP_ROTATE:
        *b = true;
        break;
    case OP_ADD:
    case OP_SUB:
    case OP_SUM:
    case OP_MEAN:
    case OP_TRANSPOSE:
    case OP_UNFOLD:
    case OP_VIEW:
    case OP_NONE:
        break;
    }
}
