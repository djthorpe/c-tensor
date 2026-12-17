// Checks packed numbers: how they're stored, what uses them, and whole networks

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/gguf.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../src/kernel/cpu/kernels.h"

#define PATH "test_quantise.gguf"
#define PATH2 "test_quantise2.gguf"

static const tensor_dtype_t types[] = {TENSOR_FLOAT16, TENSOR_Q8, TENSOR_Q4};
static const char *names[] = {"float16", "Q8", "Q4"};

static int failures;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

// Like memcmp, except that 0 and -0 are the same
static bool same_values(int n, const float *a, const float *b)
{
    bool same = true;
    for (int i = 0; i < n; i++)
    {
        same = same && a[i] == b[i];
    }
    return same;
}

static uint16_t half(float value)
{
    uint16_t bits;
    cpu_pack(TENSOR_FLOAT16, 1, &value, &bits);
    return bits;
}

static void test_float16(void)
{
    // From the definition of the format
    check("float16: simple", half(0) == 0 && half(1) == 0x3C00 && half(-2) == 0xC000 && half(0.5f) == 0x3800 && half(65504) == 0x7BFF);
    check("float16: too large", half(65520) == 0x7C00 && half(-INFINITY) == 0xFC00 && (half(NAN) & 0x7FFF) > 0x7C00);
    check("float16: smallest", half(0x1p-14f) == 0x0400 && half(0x1p-24f) == 1 && half(0x1p-26f) == 0);

    // 1 + 1/2048 is halfway between two, and goes to the even one
    check("float16: halfway", half(1 + 0x1p-11f) == 0x3C00 && half(1 + 3 * 0x1p-11f) == 0x3C02);

    // Unpacking and packing again gives back every one of them
    bool ok = true;
    for (uint32_t i = 0; i < 0x10000; i++)
    {
        uint16_t bits = (uint16_t)i;
        float value;
        cpu_unpack(TENSOR_FLOAT16, 1, &bits, &value);
        ok = ok && ((bits & 0x7FFF) > 0x7C00 ? isnan(value) : half(value) == bits);
    }
    check("float16: every number", ok);
}

static void test_blocks(void)
{
    // The furthest from zero is 4, so in Q4 the scale is 4 / -8 = -0.5, and the
    // numbers are stored as 8 - 2 * value: 4 is 0, 1 is 6, 0 is 8 and -1 is 10
    float x[32] = {4, 1, -1}, y[32];
    x[16] = 2;
    uint8_t q4[18], q8[34];
    cpu_pack(TENSOR_Q4, 32, x, q4);
    check("Q4: bytes", q4[0] == 0x00 && q4[1] == 0xB8 && q4[2] == 0x40 && q4[3] == 0x86 && q4[4] == 0x8A && q4[5] == 0x88 && q4[17] == 0x88);
    cpu_unpack(TENSOR_Q4, 32, q4, y);
    check("Q4: unpack", same_values(32, x, y));

    // The scale is 127 / 127 = 1
    x[0] = -127;
    cpu_pack(TENSOR_Q8, 32, x, q8);
    check("Q8: bytes", q8[0] == 0x00 && q8[1] == 0x3C && q8[2] == 0x81 && q8[3] == 1 && q8[4] == 0xFF && q8[5] == 0 && q8[18] == 2);
    cpu_unpack(TENSOR_Q8, 32, q8, y);
    check("Q8: unpack", same_values(32, x, y));

    memset(x, 0, sizeof(x));
    cpu_pack(TENSOR_Q4, 32, x, q4);
    cpu_unpack(TENSOR_Q4, 32, q4, y);
    check("a block of zeros", same_values(32, x, y));
}

// The same as unpacking first, exactly: the same sums in the same order
static void test_operations(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    const uint32_t sizes[][3] = {{1, 1, 32}, {3, 15, 64}, {2, 16, 256}, {5, 33, 288}, {40, 70, 544}};
    for (int i = 0; i < 3; i++)
    {
        bool same = true, close = true;
        for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++)
        {
            uint32_t n = sizes[s][0], k = sizes[s][1], m = sizes[s][2];
            tensor_pool_zero(pool);
            tensor_t *x = tensor_randn(pool, rng, (uint32_t[]){2, n, k, 0}, 1), *w = tensor_randn(pool, rng, (uint32_t[]){k, m, 0}, 1);
            tensor_t *packed = tensor_pack(pool, w, types[i]), *back = tensor_unpack(pool, packed);
            float worst = 0;
            for (uint32_t j = 0; j < k * m; j++)
            {
                worst = fmaxf(worst, fabsf(tensor_data(w)[j] - tensor_data(back)[j]));
            }
            // Q4 is within one step, and there are 8 up to the largest
            close = close && worst < (i == 0 ? 0.002f : i == 1 ? 0.03f : 0.65f) && tensor_bytes(packed) == cpu_packed_size(types[i], k * m);
            tensor_t *a = tensor_matmul(pool, x, packed), *b = tensor_matmul(pool, x, back);
            same = same && memcmp(tensor_data(a), tensor_data(b), 2 * n * m * sizeof(float)) == 0;

            // By the transpose
            tensor_t *y = tensor_randn(pool, rng, (uint32_t[]){2, n, m, 0}, 1);
            a = tensor_matmul_t(pool, y, packed), b = tensor_matmul_t(pool, y, back);
            same = same && a && b && memcmp(tensor_data(a), tensor_data(b), 2 * n * k * sizeof(float)) == 0;

            tensor_t *index = tensor_create_int32(pool, (uint32_t[]){2, 2, 0}, (int32_t[]){(int32_t)k - 1, 0, (int32_t)k / 2, 0});
            a = tensor_gather(pool, packed, index);
            b = tensor_gather(pool, back, index);
            same = same && memcmp(tensor_data(a), tensor_data(b), 4 * m * sizeof(float)) == 0;

            // And from a list
            tensor_pool_lazy(pool, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);
            a = tensor_sum(pool, tensor_matmul(pool, tensor_relu(pool, x), packed));
            b = tensor_sum(pool, tensor_matmul(pool, tensor_relu(pool, x), back));
            same = same && tensor_run(tensor_add(pool, tensor_keep(a), tensor_keep(b))) && fabsf(tensor_item(a) - tensor_item(b)) <= 1e-3f * (1 + fabsf(tensor_item(b)));
            tensor_pool_lazy(pool, 0);
        }
        char text[64];
        snprintf(text, sizeof(text), "%s: close to what was packed", names[i]);
        check(text, close);
        snprintf(text, sizeof(text), "%s: the same as unpacking first", names[i]);
        check(text, same);
    }
}

// A row which is too long to unpack all at once
static void test_long(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    tensor_pool_zero(pool);
    const uint32_t k = 4096 + 64;
    tensor_t *x = tensor_randn(pool, rng, (uint32_t[]){3, k, 0}, 1), *w = tensor_randn(pool, rng, (uint32_t[]){2, k, 0}, 1);
    bool ok = true;
    for (int i = 0; i < 3; i++)
    {
        tensor_t *packed = tensor_pack(pool, w, types[i]);
        tensor_t *a = tensor_matmul_t(pool, x, packed), *b = tensor_matmul_t(pool, x, tensor_unpack(pool, packed));
        for (uint32_t j = 0; j < 6; j++)
        {
            ok = ok && fabsf(tensor_data(a)[j] - tensor_data(b)[j]) < 1e-3f;
        }
    }
    check("long rows", ok);
}

static void test_refused(tensor_pool_t *pool)
{
    tensor_pool_zero(pool);
    tensor_t *w = tensor_mat(pool, 4, 32, NULL), *odd = tensor_mat(pool, 4, 33, NULL), *x = tensor_mat(pool, 2, 4, NULL);
    tensor_t *q = tensor_pack(pool, w, TENSOR_Q4);
    check("rows which aren't whole blocks", tensor_pack(pool, odd, TENSOR_Q8) == NULL && tensor_pack(pool, odd, TENSOR_FLOAT16) != NULL);
    check("only float32 can be packed", tensor_pack(pool, q, TENSOR_Q8) == NULL && tensor_pack(pool, w, TENSOR_INT32) == NULL && tensor_unpack(pool, w) == NULL);
    check("other operations", tensor_add(pool, q, q) == NULL && tensor_matmul(pool, q, w) == NULL && tensor_relu(pool, q) == NULL && tensor_slice(pool, q, 1, 1) == NULL);
    tensor_t *square = tensor_pack(pool, tensor_mat(pool, 32, 32, NULL), TENSOR_Q4);
    check("packed times packed", tensor_matmul(pool, square, square) == NULL && tensor_matmul_t(pool, square, square) == NULL && tensor_gather(pool, square, square) == NULL);
    check("no gradients", tensor_param(pool, q) == NULL && tensor_matmul(pool, tensor_param(pool, x), q) == NULL && tensor_matmul_t(pool, tensor_param(pool, w), q) == NULL);
}

static long file_size(const char *path)
{
    FILE *f = fopen(path, "rb");
    long size = f && fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (f != NULL)
    {
        fclose(f);
    }
    return size;
}

static bool same_files(const char *a, const char *b)
{
    FILE *f = fopen(a, "rb"), *g = fopen(b, "rb");
    bool ok = f != NULL && g != NULL;
    int c = 0;
    while (ok && c != EOF)
    {
        c = fgetc(f);
        ok = c == fgetc(g);
    }
    if (f != NULL)
    {
        fclose(f);
    }
    if (g != NULL)
    {
        fclose(g);
    }
    return ok;
}

static void test_network(tensor_pool_t *pool)
{
    tensor_pool_t *params = tensor_pool_create(8 << 20);
    nn_t *net = nn_create(params, tensor_math_rand_generator_create(params, 1));
    nn_tokens(net, 50, 64, 16);
    nn_transformer(net, 64, 4);
    nn_layernorm(net, 64);
    nn_linear(net, 64, 50); // Its rows aren't whole blocks
    int32_t tokens[16];
    for (int i = 0; i < 16; i++)
    {
        tokens[i] = i * 7 % 50;
    }
    tensor_t *x = tensor_create_int32(params, (uint32_t[]){1, 16, 0}, tokens);
    nn_save(net, PATH);
    long size = file_size(PATH);
    for (int i = 0; i < 3; i++)
    {
        tensor_pool_zero(pool);
        bool ok = nn_save_as(net, PATH, types[i]) && file_size(PATH) < size;
        size = file_size(PATH);
        nn_t *packed = nn_load(params, tensor_math_rand_generator_create(params, 2), PATH);
        ok = ok && packed != NULL && tensor_dtype(nn_weight(packed, 0)) == types[i];
        ok = ok && tensor_dtype(nn_weight(packed, 3)) == (i == 0 ? TENSOR_FLOAT16 : TENSOR_FLOAT32);
        tensor_t *a = nn_forward(pool, net, x), *b = nn_forward(pool, packed, x);
        float worst = 0;
        for (uint32_t j = 0; ok && j < 16 * 50; j++)
        {
            worst = fmaxf(worst, fabsf(tensor_data(a)[j] - tensor_data(b)[j]));
        }
        ok = ok && worst > 0 && worst < (i == 0 ? 0.01f : i == 1 ? 0.2f : 2);
        char text[80];
        snprintf(text, sizeof(text), "%s: a network (%ld bytes, within %.5f)", names[i], size, worst);
        check(text, ok);

        // Writing, with and without remembering
        int32_t one[16] = {1, 2}, two[16] = {1, 2};
        nn_memory_t *memory = nn_memory_create(params, packed);
        ok = ok && nn_generate(pool, packed, NULL, one, 2, 16, -1, NULL) == 16 && nn_generate(pool, packed, memory, two, 2, 16, -1, NULL) == 16;
        snprintf(text, sizeof(text), "%s: writing", names[i]);
        check(text, ok && memcmp(one, two, sizeof(one)) == 0);

        snprintf(text, sizeof(text), "%s: saving it again", names[i]);
        check(text, ok && nn_save(packed, PATH2) && same_files(PATH, PATH2) && !nn_save_as(packed, PATH2, TENSOR_Q4));

        nn_sgd(packed, 1);
        nn_weight_decay(packed, 1, 0.1f);
        nn_zero_grad(packed);
        ok = ok && nn_forward_train(pool, packed, x) == NULL && !nn_adam(packed, 1) && isnan(nn_clip_grad(packed, 1));
        snprintf(text, sizeof(text), "%s: can't be trained", names[i]);
        check(text, ok && nn_save(packed, PATH2) && same_files(PATH, PATH2));

        // Unless it's unpacked, when it starts with the same predictions
        nn_t *again = nn_load_unpacked(params, tensor_math_rand_generator_create(params, 2), PATH);
        tensor_t *c = nn_forward_train(pool, again, x), *labels = tensor_create_int32(pool, (uint32_t[]){16, 0}, &tokens[0]);
        ok = again != NULL && c != NULL && tensor_dtype(nn_weight(again, 0)) == TENSOR_FLOAT32;
        worst = 0;
        for (uint32_t j = 0; ok && j < 16 * 50; j++)
        {
            worst = fmaxf(worst, fabsf(tensor_data(b)[j] - tensor_data(c)[j]));
        }
        tensor_t *loss = ok ? tensor_cross_entropy(pool, tensor_reshape(pool, c, (uint32_t[]){16, 50, 0}), labels) : NULL;
        float start = loss ? tensor_item(loss) : NAN;
        ok = ok && worst < 1e-4f && tensor_backward(loss) && nn_adam(again, 0.01f);
        c = ok ? nn_forward(pool, again, x) : NULL;
        loss = c ? tensor_cross_entropy(pool, tensor_reshape(pool, c, (uint32_t[]){16, 50, 0}), labels) : NULL;
        snprintf(text, sizeof(text), "%s: can be trained when it's unpacked", names[i]);
        check(text, loss != NULL && tensor_item(loss) < start);
    }
    check("the network itself is as it was", tensor_dtype(nn_weight(net, 0)) == TENSOR_FLOAT32 && nn_forward_train(pool, net, x) != NULL);
    check("int32", !nn_save_as(net, PATH2, TENSOR_INT32));
    remove(PATH);
    remove(PATH2);
    tensor_pool_destroy(params);
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(64 << 20), *keep = tensor_pool_create(4096);
    test_float16();
    test_blocks();
    test_operations(pool, tensor_math_rand_generator_create(keep, 1));
    test_long(pool, tensor_math_rand_generator_create(keep, 4));
    test_refused(pool);
    test_network(pool);
    tensor_pool_destroy(keep);
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
