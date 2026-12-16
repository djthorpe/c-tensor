#include <math.h>
#include <stdio.h>
#include <string.h>
#include "tensor_private.h"
#include "kernel/cpu/kernels.h"

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// The number of elements in a shape, or zero if it's empty or there are more
// than UINT32_MAX. Checking at every step means the product can't overflow.
static uint64_t tensor_count_elems(uint8_t ndims, const uint32_t *dims)
{
    uint64_t nelems = 1;
    for (uint8_t i = 0; i < ndims; i++)
    {
        nelems *= dims[i];
        if (nelems > UINT32_MAX)
        {
            return 0;
        }
    }
    return nelems;
}

tensor_t *tensor_alloc_shape(tensor_pool_t *pool, tensor_dtype_t dtype, uint8_t ndims, const uint32_t *dims)
{
    assert(pool);
    if (ndims > TENSOR_MAX_DIMS)
    {
        debug("tensor_alloc: too many dimensions (%u)\n", ndims);
        return NULL;
    }

    // Count the elements
    uint64_t nelems = tensor_count_elems(ndims, dims);
    if (nelems == 0)
    {
        debug("tensor_alloc: bad number of elements\n");
        return NULL;
    }

    uint32_t id;
    tensor_t *t = tensor_pool_alloc(pool, sizeof(tensor_t), &id);
    if (t == NULL)
    {
        return NULL;
    }
    t->id = id;
    t->pool = pool;
    t->dtype = dtype;
    t->ndims = ndims;
    t->nelems = (uint32_t)nelems;
    for (uint8_t i = 0; i < ndims; i++)
    {
        t->dims[i] = dims[i];
    }
    return t;
}

bool tensor_is_packed(tensor_dtype_t dtype)
{
    return dtype != TENSOR_FLOAT32 && dtype != TENSOR_INT32;
}

bool tensor_fits(tensor_dtype_t dtype, uint8_t ndims, const uint32_t *dims)
{
    bool blocks = dtype == TENSOR_Q8 || dtype == TENSOR_Q4;
    return !blocks || (ndims > 0 && dims[ndims - 1] % TENSOR_BLOCK == 0);
}

tensor_t *tensor_alloc(tensor_pool_t *pool, tensor_dtype_t dtype, uint8_t ndims, const uint32_t *dims)
{
    if (!tensor_fits(dtype, ndims, dims))
    {
        debug("tensor_alloc: the last dimension must be a multiple of %d\n", TENSOR_BLOCK);
        return NULL;
    }
    tensor_t *t = tensor_alloc_shape(pool, dtype, ndims, dims);
    if (t == NULL)
    {
        return NULL;
    }
    t->packed = tensor_pool_alloc(pool, cpu_packed_size(dtype, t->nelems), NULL);
    return t->data ? t : NULL;
}

bool tensor_alloc_grad(tensor_pool_t *pool, tensor_t *t)
{
    assert(t);
    if (t->dtype != TENSOR_FLOAT32)
    {
        debug("tensor_alloc_grad: only float32 tensors have gradients\n");
        return false;
    }
    if (t->grad == NULL)
    {
        t->grad = tensor_pool_alloc(pool, t->nelems * sizeof(float), NULL);
    }
    t->needs_grad = t->grad != NULL;
    return t->needs_grad;
}

///////////////////////////////////////////////////////////////////////////////
// CREATE TENSORS

int tensor_count_dims(const uint32_t *dims)
{
    int ndims = 0;
    while (dims != NULL && dims[ndims] != 0)
    {
        if (++ndims > TENSOR_MAX_DIMS)
        {
            debug("tensor: too many dimensions\n");
            return -1;
        }
    }
    return ndims;
}

tensor_t *tensor_create(tensor_pool_t *pool, const uint32_t *dims, const float *data)
{
    int ndims = tensor_count_dims(dims);
    if (ndims < 0)
    {
        return NULL;
    }
    tensor_t *t = tensor_alloc(pool, TENSOR_FLOAT32, (uint8_t)ndims, dims);
    if (t != NULL && data != NULL)
    {
        memcpy(t->data, data, t->nelems * sizeof(float));
    }
    return t;
}

tensor_t *tensor_create_int32(tensor_pool_t *pool, const uint32_t *dims, const int32_t *data)
{
    int ndims = tensor_count_dims(dims);
    if (ndims < 0)
    {
        return NULL;
    }
    tensor_t *t = tensor_alloc(pool, TENSOR_INT32, (uint8_t)ndims, dims);
    if (t != NULL && data != NULL)
    {
        memcpy(t->idata, data, t->nelems * sizeof(int32_t));
    }
    return t;
}

tensor_t *tensor_scalar(tensor_pool_t *pool, float value)
{
    return tensor_create(pool, NULL, &value);
}

tensor_t *tensor_vec(tensor_pool_t *pool, uint32_t n, const float *data)
{
    return tensor_create(pool, (uint32_t[]){n, 0}, data);
}

tensor_t *tensor_mat(tensor_pool_t *pool, uint32_t rows, uint32_t cols, const float *data)
{
    return tensor_create(pool, (uint32_t[]){rows, cols, 0}, data);
}

tensor_t *tensor_randn(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const uint32_t *dims, float stddev)
{
    assert(rng);
    tensor_t *t = tensor_create(pool, dims, NULL);
    if (t == NULL)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < t->nelems; i++)
    {
        t->data[i] = (float)tensor_math_randn_float64(rng, 0.0, stddev);
    }
    return t;
}

tensor_t *tensor_pack(tensor_pool_t *pool, tensor_t *t, tensor_dtype_t dtype)
{
    if (t == NULL || !tensor_is_packed(dtype) || t->dtype != TENSOR_FLOAT32 || t->data == NULL)
    {
        debug("tensor_pack: need a float32 tensor with values, and a packed type\n");
        return NULL;
    }
    tensor_t *packed = tensor_alloc(pool, dtype, t->ndims, t->dims);
    if (packed != NULL)
    {
        cpu_pack(dtype, t->nelems, t->data, packed->packed);
    }
    return packed;
}

tensor_t *tensor_unpack(tensor_pool_t *pool, tensor_t *t)
{
    if (t == NULL || !tensor_is_packed(t->dtype))
    {
        debug("tensor_unpack: need a packed tensor\n");
        return NULL;
    }
    tensor_t *values = tensor_alloc(pool, TENSOR_FLOAT32, t->ndims, t->dims);
    if (values != NULL)
    {
        cpu_unpack(t->dtype, t->nelems, t->packed, values->data);
    }
    return values;
}

///////////////////////////////////////////////////////////////////////////////
// VIEWS

// A view of a's elements from offset onwards. Values are stored row-major, so
// any run of whole rows is one unbroken stretch of memory: a pointer to where
// it starts is all that's needed.
static tensor_t *tensor_view(tensor_pool_t *pool, tensor_t *a, size_t offset, uint8_t ndims, const uint32_t *dims)
{
    if (!tensor_ready(pool, a))
    {
        return NULL;
    }
    if (tensor_is_packed(a->dtype))
    {
        debug("tensor: a packed tensor can't be sliced or reshaped\n");
        return NULL;
    }
    tensor_t *t = tensor_alloc_shape(pool, a->dtype, ndims, dims);
    if (t == NULL)
    {
        return NULL;
    }
    assert(offset + t->nelems <= a->nelems);
    if (a->pending)
    {
        // There's nowhere to point to yet
        t->op = OP_VIEW;
        t->a = a;
        t->offset = offset;
        t->needs_grad = a->needs_grad && !pool->nograd;
        tensor_list_add(t);
        return t;
    }
    if (a->dtype == TENSOR_INT32)
    {
        t->idata = a->idata + offset;
    }
    else
    {
        t->data = a->data + offset;
    }
    if (a->grad && !pool->nograd)
    {
        t->grad = a->grad + offset;
        t->needs_grad = a->needs_grad;
        t->op = OP_VIEW;
        t->a = a;
    }
    return t;
}

tensor_t *tensor_slice(tensor_pool_t *pool, tensor_t *t, uint32_t start, uint32_t n)
{
    if (t == NULL)
    {
        return NULL;
    }
    if (t->ndims == 0 || n == 0 || start >= t->dims[0] || n > t->dims[0] - start)
    {
        debug("tensor_slice: out of range\n");
        return NULL;
    }
    uint32_t dims[TENSOR_MAX_DIMS];
    memcpy(dims, t->dims, sizeof(dims));
    dims[0] = n;
    size_t row = t->nelems / t->dims[0];
    return tensor_view(pool, t, start * row, t->ndims, dims);
}

tensor_t *tensor_reshape(tensor_pool_t *pool, tensor_t *t, const uint32_t *dims)
{
    int ndims = tensor_count_dims(dims);
    if (t == NULL || ndims < 0)
    {
        return NULL;
    }
    if (tensor_count_elems((uint8_t)ndims, dims) != t->nelems)
    {
        debug("tensor_reshape: the number of elements must stay the same\n");
        return NULL;
    }
    return tensor_view(pool, t, 0, (uint8_t)ndims, dims);
}

///////////////////////////////////////////////////////////////////////////////
// TENSOR INFORMATION

// Returns false if there are no values to read
static bool tensor_check_run(const tensor_t *t)
{
    if (t->data == NULL)
    {
        debug("tensor: %s\n", t->pending ? "it hasn't been run yet" : "its values weren't kept: see tensor_keep");
    }
    return t->data != NULL;
}

uint32_t tensor_id(tensor_t *t)
{
    assert(t);
    return t->id;
}

tensor_dtype_t tensor_dtype(tensor_t *t)
{
    assert(t);
    return t->dtype;
}

uint8_t tensor_ndims(tensor_t *t)
{
    assert(t);
    return t->ndims;
}

uint32_t tensor_dim(tensor_t *t, uint8_t i)
{
    assert(t);
    assert(i < t->ndims);
    return t->dims[i];
}

uint32_t tensor_nelems(tensor_t *t)
{
    assert(t);
    return t->nelems;
}

size_t tensor_bytes(tensor_t *t)
{
    assert(t);
    return cpu_packed_size(t->dtype, t->nelems);
}

size_t tensor_dtype_bytes(tensor_dtype_t dtype, size_t n)
{
    return cpu_packed_size(dtype, n);
}

float *tensor_data(tensor_t *t)
{
    assert(t);
    assert(t->dtype == TENSOR_FLOAT32);
    tensor_check_run(t);
    return t->data;
}

int32_t *tensor_data_int32(tensor_t *t)
{
    assert(t);
    assert(t->dtype == TENSOR_INT32);
    return t->idata;
}

float *tensor_grad(tensor_t *t)
{
    assert(t);
    return t->grad;
}

float tensor_item(tensor_t *t)
{
    assert(t);
    assert(t->nelems == 1 && !tensor_is_packed(t->dtype));
    if (!tensor_check_run(t))
    {
        return NAN;
    }
    return t->dtype == TENSOR_INT32 ? (float)t->idata[0] : t->data[0];
}

///////////////////////////////////////////////////////////////////////////////
// PRINT

static void tensor_print_values(const tensor_t *t, const float *values)
{
    // Print as rows of the last dimension
    uint32_t cols = t->ndims ? t->dims[t->ndims - 1] : 1;
    for (uint32_t i = 0; i < t->nelems; i++)
    {
        if (values == NULL)
        {
            printf("%s%9d", i % cols == 0 ? "  " : " ", t->idata[i]);
        }
        else
        {
            printf("%s%9.4f", i % cols == 0 ? "  " : " ", values[i]);
        }
        if (i % cols == cols - 1)
        {
            printf("\n");
        }
    }
}

void tensor_print(const char *name, tensor_t *t)
{
    if (t == NULL)
    {
        printf("%s: NULL\n", name ? name : "tensor");
        return;
    }
    printf("%s [", name ? name : "tensor");
    for (uint8_t i = 0; i < t->ndims; i++)
    {
        printf(i ? ",%u" : "%u", t->dims[i]);
    }
    printf("]\n");
    if (t->data == NULL)
    {
        printf("  (%s)\n", t->pending ? "not run yet" : "not kept");
        return;
    }
    if (tensor_is_packed(t->dtype))
    {
        printf("  (packed into %zu bytes)\n", tensor_bytes(t));
        return;
    }
    tensor_print_values(t, t->dtype == TENSOR_INT32 ? NULL : t->data);
    if (t->grad)
    {
        printf("  grad:\n");
        tensor_print_values(t, t->grad);
    }
}
