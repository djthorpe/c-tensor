// Checks the operations attention is made from, batches of matrix multiplies,
// transpose and layer normalisation, against values worked out by hand.

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <tensor/tensor.h>

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

// Check the shape, which ends with a zero, and the values
static bool equals(tensor_t *t, const uint32_t *dims, const float *want)
{
    uint32_t n = 1, ndims = 0;
    for (; t != NULL && dims[ndims] != 0; ndims++)
    {
        if (ndims >= tensor_ndims(t) || tensor_dim(t, ndims) != dims[ndims])
        {
            return false;
        }
        n *= dims[ndims];
    }
    if (t == NULL || tensor_ndims(t) != ndims)
    {
        return false;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        if (!(fabsf(tensor_data(t)[i] - want[i]) < 1e-4f))
        {
            return false;
        }
    }
    return true;
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(1 << 20);

    // Two 2x2 matrices: [1 2; 3 4] and [5 6; 7 8]
    tensor_t *a = tensor_create(pool, (uint32_t[]){2, 2, 2, 0}, (float[]){1, 2, 3, 4, 5, 6, 7, 8});
    // Swap the columns, and double
    tensor_t *b = tensor_create(pool, (uint32_t[]){2, 2, 2, 0}, (float[]){0, 1, 1, 0, 2, 0, 0, 2});
    check("matmul: a batch of pairs", equals(tensor_matmul(pool, a, b), (uint32_t[]){2, 2, 2, 0}, (float[]){2, 1, 4, 3, 10, 12, 14, 16}));
    tensor_t *sum = tensor_mat(pool, 2, 1, (float[]){1, 1});
    check("matmul: one matrix for the batch", equals(tensor_matmul(pool, a, sum), (uint32_t[]){2, 2, 1, 0}, (float[]){3, 7, 11, 15}));
    check("matmul: different batches", tensor_matmul(pool, a, tensor_create(pool, (uint32_t[]){3, 2, 2, 0}, NULL)) == NULL);
    check("matmul: a batch on the right only", tensor_matmul(pool, sum, tensor_create(pool, (uint32_t[]){2, 1, 2, 0}, NULL)) == NULL);
    check("matmul: sizes don't match", tensor_matmul(pool, a, tensor_mat(pool, 3, 2, NULL)) == NULL);

    tensor_t *m = tensor_mat(pool, 2, 3, (float[]){1, 2, 3, 4, 5, 6});
    float turned[] = {1, 4, 2, 5, 3, 6};
    check("transpose", equals(tensor_transpose(pool, m, 0, 1), (uint32_t[]){3, 2, 0}, turned));
    check("transpose: either order", equals(tensor_transpose(pool, m, 1, 0), (uint32_t[]){3, 2, 0}, turned));
    check("transpose: first two of three", equals(tensor_transpose(pool, a, 0, 1), (uint32_t[]){2, 2, 2, 0}, (float[]){1, 2, 5, 6, 3, 4, 7, 8}));
    check("transpose: last two of three", equals(tensor_transpose(pool, a, 1, 2), (uint32_t[]){2, 2, 2, 0}, (float[]){1, 3, 2, 4, 5, 7, 6, 8}));
    check("transpose: outer two of three", equals(tensor_transpose(pool, a, 0, 2), (uint32_t[]){2, 2, 2, 0}, (float[]){1, 5, 3, 7, 2, 6, 4, 8}));
    check("transpose: no such dimension", tensor_transpose(pool, m, 0, 2) == NULL);
    check("transpose: the same dimension", tensor_transpose(pool, m, 1, 1) == NULL);

    // Labels can be transposed too. The last is too large for a float to hold.
    tensor_t *labels = tensor_create_int32(pool, (uint32_t[]){2, 3, 0}, (int32_t[]){1, 2, 3, TENSOR_IGNORE, 5, 16777217});
    tensor_t *flipped = tensor_transpose(pool, labels, 0, 1);
    int32_t want[] = {1, TENSOR_IGNORE, 2, 5, 3, 16777217};
    check("transpose: int32", flipped != NULL && tensor_dim(flipped, 0) == 3 && tensor_dim(flipped, 1) == 2 &&
                                  memcmp(tensor_data_int32(flipped), want, sizeof(want)) == 0);

    // Mean 2 and variance 1, then a row with no variance at all
    tensor_t *x = tensor_mat(pool, 2, 4, (float[]){1, 3, 1, 3, 5, 5, 5, 5});
    check("layernorm", equals(tensor_layernorm(pool, x), (uint32_t[]){2, 4, 0}, (float[]){-1, 1, -1, 1, 0, 0, 0, 0}));

    // A long row of large values, which are still only 1 from their mean
    tensor_t *wide = tensor_mat(pool, 1, 4096, NULL);
    float ones[4096];
    for (int i = 0; i < 4096; i++)
    {
        ones[i] = i % 2 ? 1 : -1;
        tensor_data(wide)[i] = 1000000 + ones[i];
    }
    check("layernorm: far from zero", equals(tensor_layernorm(pool, wide), (uint32_t[]){1, 4096, 0}, ones));

    // The mean of the squares is 4, then a row of zeros
    tensor_t *squares = tensor_mat(pool, 2, 4, (float[]){2, -2, 2, -2, 0, 0, 0, 0});
    check("rmsnorm", equals(tensor_rmsnorm(pool, squares, 1e-12f), (uint32_t[]){2, 4, 0}, (float[]){1, -1, 1, -1, 0, 0, 0, 0}));
    check("rmsnorm: epsilon", equals(tensor_rmsnorm(pool, squares, 12), (uint32_t[]){2, 4, 0}, (float[]){0.5f, -0.5f, 0.5f, -0.5f, 0, 0, 0, 0}));
    check("rmsnorm: no epsilon", tensor_rmsnorm(pool, squares, 0) == NULL);

    // Position 2 turns the first pair by 2 radians, and the second by 2 / sqrt(100)
    tensor_t *points = tensor_mat(pool, 1, 4, (float[]){1, 0, 0, 1});
    check("rotate", equals(tensor_rotate(pool, points, tensor_turns(pool, 2, 1, 4, 100)), (uint32_t[]){1, 4, 0}, (float[]){cosf(2), sinf(2), -sinf(0.2f), cosf(0.2f)}));
    check("rotate: position 0 stays", equals(tensor_rotate(pool, points, tensor_turns(pool, 0, 1, 4, 100)), (uint32_t[]){1, 4, 0}, (float[]){1, 0, 0, 1}));
    check("rotate: the wrong number of positions", tensor_rotate(pool, points, tensor_turns(pool, 0, 2, 4, 100)) == NULL);
    check("rotate: an odd size", tensor_turns(pool, 0, 1, 3, 100) == NULL);

    // What it's for: two rows multiplied together only depend on how far apart they are
    tensor_t *one = tensor_mat(pool, 1, 4, (float[]){0.5f, -1, 2, 0.25f}), *two = tensor_mat(pool, 1, 4, (float[]){1, 3, -0.5f, 1});
    float alike[2];
    for (uint32_t i = 0; i < 2; i++)
    {
        const uint32_t at = i * 1000;
        alike[i] = tensor_item(tensor_sum(pool, tensor_mul(pool, tensor_rotate(pool, one, tensor_turns(pool, at + 7, 1, 4, 100)), tensor_rotate(pool, two, tensor_turns(pool, at, 1, 4, 100)))));
    }
    check("rotate: only the distance counts", fabsf(alike[0] - alike[1]) < 1e-5f);

    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
