// Checks the kernels on the GPU against the ones on the CPU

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

// When the second matrix is packed
static void test_packed(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    const tensor_dtype_t types[] = {TENSOR_FLOAT16, TENSOR_Q8, TENSOR_Q4};
    const char *names[] = {"float16", "Q8", "Q4"};
    // Blocks are 32 wide, so the widths between those are only for float16
    const uint32_t sizes[][3] = {{1, 1, 32}, {33, 31, 64}, {65, 40, 96}, {3, 200, 1024}, {300, 129, 32}, {5, 9, 1}, {33, 31, 31}, {33, 31, 33}, {2, 70, 257}};
    for (int i = 0; i < 3; i++)
    {
        bool ok = true;
        for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++)
        {
            uint32_t n = sizes[s][0], k = sizes[s][1], m = sizes[s][2];
            if (types[i] != TENSOR_FLOAT16 && m % TENSOR_BLOCK != 0)
            {
                continue;
            }
            tensor_pool_zero(pool);
            float *a = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n * k, 0}, 1));
            float *b = tensor_data(tensor_randn(pool, rng, (uint32_t[]){k * m, 0}, 1));
            void *packed = tensor_pool_alloc(pool, cpu_packed_size(types[i], k * m), NULL);
            cpu_pack(types[i], k * m, b, packed);
            float *got = tensor_data(tensor_vec(pool, n * m + 1, NULL)), *want = tensor_data(tensor_vec(pool, n * m + 1, NULL));
            got[n * m] = want[n * m] = 7; // To check that it's left alone
            cpu_matmul_packed(n, k, m, a, types[i], packed, false, want);
            ok = ok && metal_matmul_packed(n, k, m, a, types[i], packed, false, got) && difference(n * m + 1, got, want) < 1e-4f;

            // Transposed, its rows are the ones which are whole blocks, so swap the
            // sizes: [n,m] x [m,k]
            a = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n * m, 0}, 1));
            got = tensor_data(tensor_vec(pool, n * k + 1, NULL)), want = tensor_data(tensor_vec(pool, n * k + 1, NULL));
            got[n * k] = want[n * k] = 7;
            cpu_matmul_packed(n, m, k, a, types[i], packed, true, want);
            ok = ok && metal_matmul_packed(n, m, k, a, types[i], packed, true, got) && difference(n * k + 1, got, want) < 2e-4f;
        }
        char name[64];
        snprintf(name, sizeof(name), "packed: %s", names[i]);
        check(name, ok);
    }
}

// Multiply by packed weights twice through the library, with an operation between
// them which the GPU doesn't have. Returns false if it isn't used when it should be.
static bool run_packed(tensor_pool_t *pool, tensor_dtype_t dtype, bool gpu, uint32_t flags, float *out, uint32_t n)
{
    const uint64_t sent = metal_sent();
    tensor_pool_zero(pool);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    tensor_t *x = tensor_randn(pool, rng, (uint32_t[]){64, 512, 0}, 1);
    tensor_t *w = tensor_pack(pool, tensor_randn(pool, rng, (uint32_t[]){512, 512, 0}, 0.05f), dtype);
    tensor_use_gpu(gpu);
    tensor_pool_lazy(pool, flags);
    x = tensor_matmul_t(pool, tensor_tanh(pool, tensor_matmul(pool, x, w)), w);
    bool ok = tensor_run(x) && tensor_nelems(x) == n && metal_sent() - sent == (gpu ? 2 : 0);
    tensor_pool_lazy(pool, 0);
    tensor_use_gpu(true);
    if (ok)
    {
        memcpy(out, tensor_data(x), n * sizeof(float));
    }
    return ok;
}

static void test_packed_library(tensor_pool_t *pool)
{
    static float cpu[64 * 512], now[64 * 512], batch[64 * 512];
    const uint32_t n = 64 * 512;
    const tensor_dtype_t types[] = {TENSOR_FLOAT16, TENSOR_Q8, TENSOR_Q4};
    const char *names[] = {"float16", "Q8", "Q4"};
    for (int i = 0; i < 3; i++)
    {
        bool ok = run_packed(pool, types[i], false, 0, cpu, n) && run_packed(pool, types[i], true, 0, now, n) &&
                  run_packed(pool, types[i], true, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH, batch, n);
        char name[64];
        snprintf(name, sizeof(name), "packed, through the library: %s", names[i]);
        check(name, ok && difference(n, cpu, now) < 1e-4f && difference(n, cpu, batch) < 1e-4f);
    }
}

// The operations which work on one row at a time
static void test_rows(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    // Around the size of a team of threads (32)
    const uint32_t sizes[][2] = {{1, 1}, {1, 7}, {3, 31}, {5, 32}, {4, 33}, {70, 100}, {2, 4096}};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++)
    {
        uint32_t rows = sizes[s][0], cols = sizes[s][1], n = rows * cols;
        tensor_pool_zero(pool);

        // Large values, which would overflow if the largest wasn't subtracted
        float *a = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n, 0}, 50));
        float *g = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n, 0}, 1));
        float *got = tensor_data(tensor_vec(pool, n + 1, NULL)), *want = tensor_data(tensor_vec(pool, n + 1, NULL));
        got[n] = want[n] = 7; // To check that it's left alone
        cpu_softmax(rows, cols, a, want);
        bool ok = metal_softmax(rows, cols, a, got) && difference(n + 1, got, want) < 1e-5f;

        // Added to what's already there, so use the same y for both
        float *y = tensor_data(tensor_vec(pool, n, want));
        cpu_softmax_backward_acc(rows, cols, y, g, want);
        memcpy(got, y, n * sizeof(float));
        ok = ok && metal_softmax_backward_acc(rows, cols, y, g, got) && difference(n + 1, got, want) < 1e-5f;

        // y has different values again for layer normalisation. A shift by 1000
        // checks that adding up large values doesn't lose the small differences.
        for (uint32_t i = 0; i < n; i++)
        {
            a[i] += 1000;
        }
        cpu_layernorm(rows, cols, a, want);
        ok = ok && metal_layernorm(rows, cols, a, got) && difference(n + 1, got, want) < 1e-4f;
        memcpy(y, want, n * sizeof(float));
        memcpy(got, y, n * sizeof(float));
        cpu_layernorm_backward_acc(rows, cols, a, y, g, want);
        ok = ok && metal_layernorm_backward_acc(rows, cols, a, y, g, got) && difference(n + 1, got, want) < 1e-4f;

        // y is used again, as any values will do
        for (uint32_t i = 0; i < n; i++)
        {
            a[i] -= 1000;
        }
        memcpy(want, y, n * sizeof(float));
        memcpy(got, y, n * sizeof(float));
        cpu_rmsnorm(rows, cols, 1e-5f, a, want);
        ok = ok && metal_rmsnorm(rows, cols, 1e-5f, a, got) && difference(n + 1, got, want) < 1e-4f;
        memcpy(y, want, n * sizeof(float));
        cpu_rmsnorm_backward_acc(rows, cols, 1e-5f, a, y, g, want);
        ok = ok && metal_rmsnorm_backward_acc(rows, cols, 1e-5f, a, y, g, got) && difference(n + 1, got, want) < 1e-4f;

        // With some labels to ignore, unless there's only one
        int32_t *labels = tensor_data_int32(tensor_create_int32(pool, (uint32_t[]){rows, 0}, NULL));
        for (uint32_t i = 0; i < rows; i++)
        {
            labels[i] = i % 3 == 1 ? TENSOR_IGNORE : (int32_t)(i * 31 % cols);
        }
        float *loss = tensor_data(tensor_scalar(pool, 0)), *three = tensor_data(tensor_scalar(pool, 3));
        float expected = cpu_cross_entropy(rows, cols, a, labels);
        ok = ok && metal_cross_entropy(rows, cols, a, labels, loss) && fabsf(*loss - expected) <= 1e-5f * fabsf(expected);
        memcpy(got, y, n * sizeof(float));
        memcpy(want, y, n * sizeof(float));
        cpu_cross_entropy_backward_acc(rows, cols, a, labels, 3, want);
        ok = ok && metal_cross_entropy_backward_acc(rows, cols, a, labels, three, got) && difference(n + 1, got, want) < 1e-5f;
        char name[64];
        snprintf(name, sizeof(name), "softmax, normalisation and cross-entropy [%u,%u]", rows, cols);
        check(name, ok);
    }
}

// The simple operations, where b can be broadcast. Each is sent by itself, and
// then all of them in one batch.
static void test_simple(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    const uint32_t sizes[][2] = {{1, 1}, {5, 1}, {5, 5}, {96, 32}, {700, 7}, {5000, 100}, {6000, 6000}};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++)
    {
        uint32_t n = sizes[s][0], nb = sizes[s][1];
        bool ok = true;
        for (int batch = 0; batch < 2; batch++)
        {
            tensor_pool_zero(pool);
            float *a = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n, 0}, 1));
            float *b = tensor_data(tensor_randn(pool, rng, (uint32_t[]){nb, 0}, 1));
            float *got[13], *want[13];
            for (int i = 0; i < 13; i++)
            {
                // One more at the end, to check that it's left alone
                got[i] = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n + 1, 0}, 1));
                want[i] = tensor_data(tensor_vec(pool, n + 1, got[i]));
            }
            cpu_add(n, a, nb, b, want[0]);
            cpu_sub(n, a, nb, b, want[1]);
            cpu_mul(n, a, nb, b, want[2]);
            cpu_mul_acc(n, a, nb, b, want[3]);
            cpu_axpy_acc(n, -2, a, want[4]);
            cpu_reduce_acc(n, -1, a, nb, want[5]);
            cpu_mul_reduce_acc(n, a, want[0], nb, want[6]);
            cpu_relu(n, a, want[7]);
            cpu_relu_backward_acc(n, a, want[0], want[8]);
            cpu_gelu(n, a, want[11]);
            cpu_gelu_backward_acc(n, a, want[0], want[12]);
            for (uint32_t i = 0; i < n; i++)
            {
                want[9][i] = 4;
            }
            cpu_axpy_acc(n, 1, want[9], want[10]);

            // Some of these read what an earlier one made
            ok = ok && (!batch || metal_begin());
            ok = ok && metal_add(n, a, 1, nb, b, got[0]) && metal_add(n, a, -1, nb, b, got[1]) && metal_mul(n, a, nb, b, got[2]);
            ok = ok && metal_mul_acc(n, a, nb, b, got[3]) && metal_axpy_acc(n, -2, a, got[4]) && metal_reduce_acc(n, -1, a, nb, got[5]);
            ok = ok && metal_mul_reduce_acc(n, a, got[0], nb, got[6]) && metal_relu(n, a, got[7]) && metal_relu_backward_acc(n, a, got[0], got[8]);
            ok = ok && metal_fill(n, 4, got[9]) && metal_axpy_acc(n, 1, got[9], got[10]);
            ok = ok && metal_gelu(n, a, got[11]) && metal_gelu_backward_acc(n, a, got[0], got[12]);
            ok = ok && metal_batching() == batch;
            metal_end();
            for (int i = 0; i < 13; i++)
            {
                ok = ok && difference(n + 1, got[i], want[i]) < 1e-3f;
            }
        }
        char name[64];
        snprintf(name, sizeof(name), "simple operations, %u and %u values", n, nb);
        check(name, ok);
    }
}

// Numbers far from zero, where a GPU's tanh can go wrong
static void test_gelu(tensor_pool_t *pool)
{
    tensor_pool_zero(pool);
    const float values[] = {0, -0.0f, 1e-20f, 3, -3, 5.99f, -6.01f, 20, -20, 1000, -1000, 1e12f, -1e12f, 1e20f, -1e20f};
    uint32_t n = sizeof(values) / sizeof(values[0]);
    float *a = tensor_data(tensor_vec(pool, n, values)), *g = tensor_data(tensor_vec(pool, n, NULL));
    float *got = tensor_data(tensor_vec(pool, n, NULL)), *want = tensor_data(tensor_vec(pool, n, NULL));
    cpu_gelu(n, a, want);
    check("gelu of large numbers", metal_gelu(n, a, got) && difference(n, got, want) < 1e-5f && got[9] == 1000 && got[10] == 0 && got[12] == 0 && got[14] == 0);
    for (uint32_t i = 0; i < n; i++)
    {
        g[i] = 1;
        got[i] = want[i] = 0;
    }
    cpu_gelu_backward_acc(n, a, g, want);
    check("gelu of large numbers, backwards", metal_gelu_backward_acc(n, a, g, got) && difference(n, got, want) < 1e-5f && got[9] == 1 && got[10] == 0);
}

// The same for silu, where e^-x can be too large for a float
static void test_silu(tensor_pool_t *pool)
{
    tensor_pool_zero(pool);
    const float values[] = {0, -0.0f, 1e-20f, 3, -3, 20, -20, 100, -100, 1000, -1000, 1e20f, -1e20f, -1e38f};
    uint32_t n = sizeof(values) / sizeof(values[0]);
    float *a = tensor_data(tensor_vec(pool, n, values)), *g = tensor_data(tensor_vec(pool, n, NULL));
    float *got = tensor_data(tensor_vec(pool, n, NULL)), *want = tensor_data(tensor_vec(pool, n, NULL));
    cpu_silu(n, a, want);
    check("silu", metal_silu(n, a, got) && difference(n, got, want) < 1e-5f && want[9] == 1000 && got[9] == 1000 && want[12] == 0 && want[13] == 0 && got[13] == 0);
    for (uint32_t i = 0; i < n; i++)
    {
        g[i] = 1;
        got[i] = want[i] = 0;
    }
    cpu_silu_backward_acc(n, a, g, want);
    check("silu, backwards", metal_silu_backward_acc(n, a, g, got) && difference(n, got, want) < 1e-5f && want[11] == 1 && got[11] == 1 && want[12] == 0 && want[13] == 0 && got[13] == 0);
}

// Rotary positions, forwards and then backwards, where they're added
static void test_rotate(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    // Batch, positions and size
    const uint32_t sizes[][3] = {{1, 1, 2}, {1, 7, 64}, {18, 33, 64}};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++)
    {
        tensor_pool_zero(pool);
        const uint32_t nt = sizes[s][1] * sizes[s][2], n = sizes[s][0] * nt;
        float *a = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n, 0}, 1)), *turns = tensor_data(tensor_turns(pool, 1000, sizes[s][1], sizes[s][2], 10000));
        float *got = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n + 1, 0}, 1)), *want = tensor_data(tensor_vec(pool, n + 1, got));
        cpu_rotate(n, a, nt, turns, want);
        bool ok = metal_rotate(n, a, nt, turns, got) && difference(n + 1, got, want) < 1e-5f;
        cpu_rotate_backward_acc(n, a, nt, turns, want);
        ok = ok && metal_rotate_backward_acc(n, a, nt, turns, got) && difference(n + 1, got, want) < 1e-5f;
        char name[64];
        snprintf(name, sizeof(name), "rotate [%u,%u,%u]", sizes[s][0], sizes[s][1], sizes[s][2]);
        check(name, ok);
    }
}

static void test_transpose(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    // Outer, a, middle, b, inner, as cpu_transpose
    const uint32_t sizes[][5] = {{1, 1, 1, 1, 1}, {1, 5, 1, 7, 1}, {3, 4, 1, 16, 8}, {2, 3, 4, 5, 6}};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++)
    {
        const uint32_t *d = sizes[s], n = d[0] * d[1] * d[2] * d[3] * d[4];
        bool ok = true;
        for (int acc = 0; acc < 2; acc++)
        {
            tensor_pool_zero(pool);
            float *x = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n, 0}, 1));
            float *got = tensor_data(tensor_randn(pool, rng, (uint32_t[]){n + 1, 0}, 1));
            float *want = tensor_data(tensor_vec(pool, n + 1, got));
            cpu_transpose(d[0], d[1], d[2], d[3], d[4], x, want, acc);
            ok = ok && metal_transpose(d[0], d[1], d[2], d[3], d[4], x, got, acc) && difference(n + 1, got, want) < 1e-6f;
        }
        char name[64];
        snprintf(name, sizeof(name), "transpose [%u,%u,%u,%u,%u]", d[0], d[1], d[2], d[3], d[4]);
        check(name, ok);
    }
}

// The same operations through the library, large enough for it to choose the GPU,
// forwards and backwards. Sets the loss and the gradients of the input.
static bool run_rows(tensor_pool_t *pool, uint32_t operation, bool gpu, float *loss, float *grad)
{
    tensor_pool_zero(pool);
    tensor_use_gpu_for(gpu ? operation : 0);
    const uint32_t rows = 64, cols = 4096;
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    tensor_t *x = tensor_param(pool, tensor_randn(pool, rng, (uint32_t[]){rows, cols, 0}, 3));
    tensor_t *t;
    if (operation == TENSOR_GPU_CROSS_ENTROPY)
    {
        tensor_t *labels = tensor_create_int32(pool, (uint32_t[]){rows, 0}, NULL);
        for (uint32_t i = 0; i < rows; i++)
        {
            tensor_data_int32(labels)[i] = i % 5 == 0 ? TENSOR_IGNORE : (int32_t)(i * 61 % cols);
        }
        t = tensor_cross_entropy(pool, x, labels);
    }
    else
    {
        // Multiplied by different numbers, as the sum of a row is always the same
        t = operation == TENSOR_GPU_SOFTMAX ? tensor_softmax(pool, x) : tensor_layernorm(pool, x);
        t = tensor_sum(pool, tensor_mul(pool, t, tensor_randn(pool, rng, (uint32_t[]){rows, cols, 0}, 1)));
    }
    bool ok = tensor_backward(t);
    *loss = tensor_item(t);
    memcpy(grad, tensor_grad(x), (size_t)rows * cols * sizeof(float));
    return ok;
}

static void test_library(tensor_pool_t *pool)
{
    const struct
    {
        const char *name;
        uint32_t operation;
    } cases[] = {
        {"the library: softmax", TENSOR_GPU_SOFTMAX},
        {"the library: layernorm", TENSOR_GPU_LAYERNORM},
        {"the library: cross-entropy", TENSOR_GPU_CROSS_ENTROPY},
    };
    const uint32_t n = 64 * 4096;
    float *cpu = malloc(n * sizeof(float)), *gpu = malloc(n * sizeof(float));
    for (size_t i = 0; cpu != NULL && gpu != NULL && i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        float a, b;
        bool ok = run_rows(pool, cases[i].operation, false, &a, cpu) && run_rows(pool, cases[i].operation, true, &b, gpu);

        // They round differently, so if every gradient is the same, the GPU wasn't used
        check(cases[i].name, ok && fabsf(a - b) < 1e-3f && difference(n, cpu, gpu) < 1e-4f && memcmp(cpu, gpu, n * sizeof(float)) != 0);
    }
    free(cpu);
    free(gpu);
    tensor_use_gpu(true);
}

// One training step of a GPT large enough to use the GPU. Copies the gradient
// of the first weights, and returns the loss.
static float train(tensor_pool_t *pool, bool gpu, uint32_t lazy, float *grad, uint32_t size)
{
    tensor_use_gpu(gpu);
    tensor_pool_zero(pool);
    tensor_pool_lazy(pool, lazy);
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
    tensor_pool_lazy(pool, 0);
    tensor_use_gpu(true);
    return value;
}

// Multiply by the same small matrix many times, with another operation in between,
// and then train on the result
static void run_chain(tensor_pool_t *pool, uint32_t lazy, tensor_t *(*between)(tensor_pool_t *, tensor_t *), float grad[64 * 64])
{
    tensor_pool_zero(pool);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    tensor_t *w = tensor_param(pool, tensor_randn(pool, rng, (uint32_t[]){64, 64, 0}, 0.15f));
    tensor_t *x = tensor_randn(pool, rng, (uint32_t[]){64, 64, 0}, 1);
    tensor_pool_lazy(pool, lazy);
    for (int i = 0; i < 32; i++)
    {
        x = between(pool, tensor_matmul(pool, x, w));
    }
    bool ok = tensor_backward(tensor_sum(pool, x));
    tensor_pool_lazy(pool, 0);
    memcpy(grad, tensor_grad(w), 64 * 64 * sizeof(float));
    grad[0] = ok ? grad[0] : NAN;
}

// A list which is only worth a batch if the CPU doesn't have to wait each time.
// The GPU rounds differently, so exactly the same means that it wasn't used.
static void test_waits(tensor_pool_t *pool)
{
    static float now[64 * 64], batch[64 * 64];
    const uint32_t flags = TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH;
    run_chain(pool, 0, tensor_tanh, now);
    run_chain(pool, flags, tensor_tanh, batch);
    check("a wait after every operation isn't worth a batch", !isnan(now[0]) && memcmp(now, batch, sizeof(now)) == 0);
    run_chain(pool, 0, tensor_relu, now);
    run_chain(pool, flags, tensor_relu, batch);
    check("no waits is worth a batch", !isnan(batch[0]) && memcmp(now, batch, sizeof(now)) != 0);

    // A row times a column, where nearly all of each tile would be zeros. It's
    // left to the CPU, even in a batch.
    float sums[2];
    for (int i = 0; i < 2; i++)
    {
        tensor_pool_zero(pool);
        tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
        tensor_t *a = tensor_randn(pool, rng, (uint32_t[]){1, 1 << 22, 0}, 1), *b = tensor_randn(pool, rng, (uint32_t[]){1 << 22, 1, 0}, 1);
        tensor_pool_lazy(pool, i == 1 ? flags : 0);
        tensor_t *t = tensor_matmul(pool, a, b);
        sums[i] = tensor_run(t) ? tensor_item(t) : NAN;
        tensor_pool_lazy(pool, 0);
    }
    check("too much waste isn't worth a batch", sums[0] == sums[1]);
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
    test_packed(pool, rng);
    test_packed_library(pool);
    test_rows(pool, rng);
    test_simple(pool, rng);
    test_gelu(pool);
    test_silu(pool);
    test_rotate(pool, rng);
    test_transpose(pool, rng);
    test_library(pool);

    float cpu[10 * 128], gpu[10 * 128];
    float a = train(pool, false, 0, cpu, 10 * 128), b = train(pool, true, 0, gpu, 10 * 128);
    check("training a GPT", fabsf(a - b) < 1e-4f && difference(10 * 128, cpu, gpu) < 1e-4f && cpu[0] != 0);

    b = train(pool, true, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH, gpu, 10 * 128);
    check("training a GPT in batches", fabsf(a - b) < 1e-4f && difference(10 * 128, cpu, gpu) < 1e-4f && !metal_batching());

    test_waits(pool);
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
    check("turned off", !tensor_use_gpu(false) && !metal_matmul(1, 2, 2, 2, z, false, z, false, z, false) && z[0] == 1);
    check("turned on again", tensor_use_gpu(true));

    // One operation at a time
    bool some = tensor_use_gpu_for(TENSOR_GPU_SOFTMAX) && metal_softmax(2, 2, z, z) && !metal_matmul(1, 2, 2, 2, z, false, z, false, z, false);
    check("only softmax", some && !tensor_use_gpu_for(0) && tensor_use_gpu(true));
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
