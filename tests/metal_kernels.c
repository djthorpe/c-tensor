// Checks matrix multiplication on the GPU against the CPU

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "../src/kernel/cpu/kernels.h"
#include "../src/kernel/metal/kernels.h"

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

// The largest difference between two lists of values, or NAN if there's one in
// either. A comparison with NAN is always false, so check for it first.
static float difference(uint32_t n, const float *a, const float *b)
{
    float worst = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d))
        {
            return NAN;
        }
        worst = d > worst ? d : worst;
    }
    return worst;
}

static void test_matmul(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    // Around the size of a block (8) and of a tile (32), and long thin ones
    const uint32_t sizes[][4] = {
        {1, 1, 1, 1}, {1, 8, 8, 8}, {1, 32, 32, 32}, {1, 33, 31, 34}, {3, 7, 9, 5}, {1, 1, 100, 1}, {1, 100, 1, 70}, {5, 65, 40, 33}, {2, 1, 64, 257}, {1, 300, 129, 31},
    };
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++)
    {
        uint32_t batch = sizes[s][0], n = sizes[s][1], k = sizes[s][2], m = sizes[s][3];
        bool ok = true;
        for (int how = 0; how < 8; how++)
        {
            bool ta = how & 1, tb = how & 2, acc = how & 4;
            tensor_pool_zero(pool);
            float *a = tensor_data(tensor_randn(pool, rng, (uint32_t[]){batch * n * k, 0}, 1));
            float *b = tensor_data(tensor_randn(pool, rng, (uint32_t[]){batch * k * m, 0}, 1));
            // One more at the end, to check that it's left alone
            float *got = tensor_data(tensor_randn(pool, rng, (uint32_t[]){batch * n * m + 1, 0}, 1));
            float *want = tensor_data(tensor_create(pool, (uint32_t[]){batch * n * m + 1, 0}, got));
            for (uint32_t i = 0; i < batch; i++)
            {
                cpu_matmul(n, k, m, a + i * n * k, ta, b + i * k * m, tb, want + i * n * m, acc);
            }
            ok = ok && metal_matmul(batch, n, k, m, a, ta, b, tb, got, acc);
            ok = ok && difference(batch * n * m + 1, got, want) < 1e-4f && got[batch * n * m] == want[batch * n * m];
        }
        char name[64];
        snprintf(name, sizeof(name), "%u of [%u,%u] x [%u,%u]", batch, n, k, k, m);
        check(name, ok);
    }
}

// One training step of a GPT large enough to use the GPU. Copies the gradient
// of the first weights, and returns the loss.
static float train(tensor_pool_t *pool, bool gpu, float *grad, uint32_t size)
{
    tensor_use_gpu(gpu);
    tensor_pool_zero(pool);
    tensor_pool_t *params = tensor_pool_create(64 << 20);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);
    nn_t *net = nn_create(params, rng);
    nn_tokens(net, 10, 128, 64);
    nn_transformer(net, 128, 4);
    nn_layernorm(net, 128);
    nn_linear(net, 128, 10);
    int32_t tokens[16 * 64];
    for (int i = 0; i < 16 * 64; i++)
    {
        tokens[i] = i * 7 % 10;
    }
    tensor_t *logits = nn_forward_train(pool, net, tensor_create_int32(pool, (uint32_t[]){16, 64, 0}, tokens));
    tensor_t *loss = tensor_cross_entropy(pool, tensor_reshape(pool, logits, (uint32_t[]){16 * 64, 10, 0}),
                                          tensor_create_int32(pool, (uint32_t[]){16 * 64, 0}, tokens));
    float value = tensor_backward(loss) ? tensor_item(loss) : NAN;
    memcpy(grad, tensor_grad(nn_weight(net, 0)), size * sizeof(float));
    tensor_pool_destroy(params);
    tensor_use_gpu(true);
    return value;
}

// Create, use and destroy pools. Several threads do this at once.
static void *use_pools(void *arg)
{
    bool *ok = arg;
    float ones[16 * 16];
    for (int i = 0; i < 16 * 16; i++)
    {
        ones[i] = 1;
    }
    for (int i = 0; i < 300; i++)
    {
        tensor_pool_t *pool = tensor_pool_create(64 * 1024);
        float *a = tensor_data(tensor_create(pool, (uint32_t[]){16 * 16, 0}, ones));
        float *out = tensor_data(tensor_create(pool, (uint32_t[]){16 * 16, 0}, ones));
        *ok = *ok && metal_matmul(1, 16, 16, 16, a, false, a, false, out, false) && out[0] == 16 && out[255] == 16;
        tensor_pool_destroy(pool);
    }
    return NULL;
}

static void test_threads(void)
{
    pthread_t threads[8];
    bool ok[8], started[8], all = true;
    for (int i = 0; i < 8; i++)
    {
        ok[i] = true;
        started[i] = pthread_create(&threads[i], NULL, use_pools, &ok[i]) == 0;
    }
    for (int i = 0; i < 8; i++)
    {
        // Only wait for those which started
        if (started[i])
        {
            pthread_join(threads[i], NULL);
        }
        all = all && started[i] && ok[i];
    }
    check("a pool for each thread", all);
}

int main(void)
{
    if (!tensor_use_gpu(true))
    {
        printf("skipped: there's no suitable GPU\n");
        return 0;
    }
    tensor_pool_t *pool = tensor_pool_create(256 << 20);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(tensor_pool_create(4096), 1);
    test_matmul(pool, rng);

    float cpu[10 * 128], gpu[10 * 128];
    float a = train(pool, false, cpu, 10 * 128), b = train(pool, true, gpu, 10 * 128);
    check("training a GPT", fabsf(a - b) < 1e-4f && difference(10 * 128, cpu, gpu) < 1e-4f && cpu[0] != 0);

    test_threads();

    // NAN isn't hidden by the values after it
    check("finding NAN", isnan(difference(3, (float[]){1, NAN, 1}, (float[]){1, 1, 1})));

    // Too large for the GPU, so the pool uses ordinary memory
    check("memory for the GPU", tensor_pool_gpu(pool) && metal_alloc(SIZE_MAX / 4) == NULL);

    // When it can't be used, it leaves the result alone
    float x[4] = {1, 2, 3, 4}, y[4] = {5, 5, 5, 5};
    check("memory which isn't from a pool", !metal_matmul(1, 2, 2, 2, x, false, x, false, y, false) && y[0] == 5);
    tensor_pool_zero(pool);
    float *z = tensor_data(tensor_mat(pool, 2, 2, x));
    check("turned off", !tensor_use_gpu(false) && !metal_matmul(1, 2, 2, 2, z, false, z, false, z + 0, false) && z[0] == 1);
    check("turned on again", tensor_use_gpu(true));
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
