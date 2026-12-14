#include <stdio.h>
#include <string.h>
#include "tensor_private.h"

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

tensor_t *tensor_alloc(tensor_pool_t *pool, tensor_dtype_t dtype, uint8_t ndims, const uint32_t *dims)
{
    assert(pool);
    if (ndims > TENSOR_MAX_DIMS)
    {
        debug("tensor_alloc: too many dimensions (%u)\n", ndims);
        return NULL;
    }

    // Count the elements
    uint64_t nelems = 1;
    for (uint8_t i = 0; i < ndims; i++)
    {
        nelems *= dims[i];
    }
    if (nelems == 0 || nelems > UINT32_MAX)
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
    // float and int32_t are both 4 bytes
    t->data = tensor_pool_alloc(pool, nelems * sizeof(float), NULL);
    if (t->data == NULL)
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
    return t->grad != NULL;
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

///////////////////////////////////////////////////////////////////////////////
// TENSOR INFORMATION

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

float *tensor_data(tensor_t *t)
{
    assert(t);
    assert(t->dtype == TENSOR_FLOAT32);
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
    assert(t->nelems == 1);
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
    tensor_print_values(t, t->dtype == TENSOR_INT32 ? NULL : t->data);
    if (t->grad)
    {
        printf("  grad:\n");
        tensor_print_values(t, t->grad);
    }
}
