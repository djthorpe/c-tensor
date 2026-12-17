// Checks looking up rows, sampling, and the embedding layer.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>

#define PATH "text_test.gguf"
#define N 10000

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

// Sample N times from the same logits, and compare with the probabilities
static bool sampled(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, float temperature, const float want[3])
{
    tensor_t *logits = tensor_mat(pool, N, 3, NULL);
    for (int i = 0; i < N; i++)
    {
        // Probabilities 0.2, 0.3 and 0.5
        tensor_data(logits)[i * 3] = logf(0.2f);
        tensor_data(logits)[i * 3 + 1] = logf(0.3f);
        tensor_data(logits)[i * 3 + 2] = logf(0.5f);
    }
    tensor_t *t = tensor_sample(pool, rng, logits, temperature);
    int counts[3] = {0};
    for (int i = 0; t != NULL && i < N; i++)
    {
        counts[tensor_data_int32(t)[i]]++;
    }
    // 0.02 is at least 4 standard deviations
    return t != NULL && fabsf((float)counts[0] / N - want[0]) < 0.02f && fabsf((float)counts[1] / N - want[1]) < 0.02f &&
           fabsf((float)counts[2] / N - want[2]) < 0.02f;
}

// Pick N times from four tokens, with chances of 0.1, 0.2, 0.3 and 0.4, after some others
static bool picked(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const tensor_pick_t *pick, const int32_t *tokens, uint32_t n, const float want[4])
{
    size_t used = tensor_pool_used(pool);
    tensor_t *logits = tensor_mat(pool, 1, 4, (float[]){logf(0.1f) + 7, logf(0.2f) + 7, logf(0.3f) + 7, logf(0.4f) + 7});
    int counts[4] = {0};
    bool ok = true;
    for (int i = 0; ok && i < N; i++)
    {
        size_t each = tensor_pool_used(pool);
        int32_t token = tensor_pick(pool, rng, logits, pick, tokens, n);
        tensor_pool_rewind(pool, each);
        ok = token >= 0 && token < 4;
        counts[ok ? token : 0]++;
    }
    for (int i = 0; i < 4; i++)
    {
        // None at all of those which are left out
        ok = ok && fabsf((float)counts[i] / N - want[i]) < 0.02f && (want[i] > 0 || counts[i] == 0);
    }
    tensor_pool_rewind(pool, used);
    return ok;
}

static bool is_odd(void *data, int32_t token)
{
    (*(int *)data)++;
    return token % 2 == 1;
}

static bool is_none(void *data, int32_t token)
{
    (void)data;
    (void)token;
    return false;
}

static void test_pick(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    const float all[4] = {0.1f, 0.2f, 0.3f, 0.4f}, two[4] = {0, 0, 3 / 7.0f, 4 / 7.0f}, best[4] = {0, 0, 0, 1};
    check("pick: the likeliest", picked(pool, rng, NULL, NULL, 0, best) && picked(pool, rng, &(tensor_pick_t){0}, NULL, 0, best));
    check("pick: temperature", picked(pool, rng, &(tensor_pick_t){.temperature = 1}, NULL, 0, all));
    check("pick: temperature 0.5", picked(pool, rng, &(tensor_pick_t){.temperature = 0.5f}, NULL, 0, (float[]){1 / 30.0f, 4 / 30.0f, 9 / 30.0f, 16 / 30.0f}));
    check("pick: top_k", picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_k = 2}, NULL, 0, two) && picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_k = 1}, NULL, 0, best));
    check("pick: top_k of them all", picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_k = 4}, NULL, 0, all) && picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_k = 9}, NULL, 0, all));
    check("pick: top_p", picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_p = 0.6f}, NULL, 0, two) && picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_p = 0.01f}, NULL, 0, best));
    check("pick: top_p of them all", picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_p = 1}, NULL, 0, all));

    // At 0.5 the largest two have 25 / 30, where at 1 they have 0.7
    check("pick: top_p after temperature", picked(pool, rng, &(tensor_pick_t){.temperature = 0.5f, .top_p = 0.8f}, NULL, 0, (float[]){0, 0, 9 / 25.0f, 16 / 25.0f}) &&
                                               picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_p = 0.8f}, NULL, 0, (float[]){0, 2 / 9.0f, 3 / 9.0f, 4 / 9.0f}));

    // The largest has 4 / 7 of what top_k leaves, but only 0.4 of everything
    check("pick: top_p after top_k", picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_k = 2, .top_p = 0.5f}, NULL, 0, best) &&
                                         picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_k = 2, .top_p = 0.6f}, NULL, 0, two));

    // Token 3 is there twice, but is only counted once. Others aren't tokens here.
    int32_t before[70] = {3, 3, -1, 4};
    check("pick: repeat", picked(pool, rng, &(tensor_pick_t){.temperature = 1, .repeat = 4}, before, 4, (float[]){1 / 7.0f, 2 / 7.0f, 3 / 7.0f, 1 / 7.0f}));
    check("pick: repeat, and the likeliest", picked(pool, rng, &(tensor_pick_t){.repeat = 4}, before, 4, (float[]){0, 0, 1, 0}));
    for (int i = 0; i < 70; i++)
    {
        before[i] = i < 6 ? 3 : 0;
    }
    check("pick: repeat forgets", picked(pool, rng, &(tensor_pick_t){.repeat = 4}, before, 70, best) && picked(pool, rng, &(tensor_pick_t){.repeat = 4}, before, 69, (float[]){0, 0, 1, 0}));

    int asked = 0;
    check("pick: allowed", picked(pool, rng, &(tensor_pick_t){.temperature = 1, .allowed = is_odd, .data = &asked}, NULL, 0, (float[]){0, 1 / 3.0f, 0, 2 / 3.0f}) && asked == 4 * N);
    check("pick: allowed, and top_p", picked(pool, rng, &(tensor_pick_t){.temperature = 1, .top_k = 3, .top_p = 0.99f, .allowed = is_odd, .data = &asked}, NULL, 0, (float[]){0, 1 / 3.0f, 0, 2 / 3.0f}));

    tensor_t *logits = tensor_mat(pool, 1, 4, NULL);
    check("pick: none allowed", tensor_pick(pool, rng, logits, &(tensor_pick_t){.allowed = is_none}, NULL, 0) == -1);
    tensor_t *certain = tensor_mat(pool, 1, 4, (float[]){0, -INFINITY, 0, -INFINITY});
    check("pick: those allowed have no chance", tensor_pick(pool, rng, certain, &(tensor_pick_t){.allowed = is_odd, .data = &asked}, NULL, 0) == -1 &&
                                                    tensor_pick(pool, rng, certain, &(tensor_pick_t){.temperature = 1, .allowed = is_odd, .data = &asked}, NULL, 0) == -1);
    check("pick: infinite temperature", tensor_pick(pool, rng, logits, &(tensor_pick_t){.temperature = INFINITY}, NULL, 0) == -1);
    check("pick: scores which aren't numbers", tensor_pick(pool, rng, tensor_mat(pool, 1, 2, (float[]){0, NAN}), NULL, NULL, 0) == -1 &&
                                                   tensor_pick(pool, rng, tensor_mat(pool, 1, 2, (float[]){0, INFINITY}), NULL, NULL, 0) == -1);
    check("pick: out of range", tensor_pick(pool, rng, logits, &(tensor_pick_t){.temperature = -1}, NULL, 0) == -1 && tensor_pick(pool, rng, logits, &(tensor_pick_t){.top_p = 1.1f}, NULL, 0) == -1 &&
                                    tensor_pick(pool, rng, logits, &(tensor_pick_t){.repeat = -1}, NULL, 0) == -1 && tensor_pick(pool, rng, logits, &(tensor_pick_t){.top_p = NAN}, NULL, 0) == -1);
    check("pick: more than one row", tensor_pick(pool, rng, tensor_mat(pool, 2, 2, NULL), NULL, NULL, 0) == -1 && tensor_pick(pool, rng, NULL, NULL, NULL, 0) == -1);

    // Compare with sorting, with many tokens
    const uint32_t many = 1000;
    bool ok = true;
    for (int i = 0; ok && i < 200; i++)
    {
        size_t used = tensor_pool_used(pool);
        tensor_t *l = tensor_randn(pool, rng, (uint32_t[]){1, many, 0}, 2);
        uint32_t k = 1 + (uint32_t)(tensor_math_rand_uint64(rng) % 50), larger = 0;
        int32_t token = tensor_pick(pool, rng, l, &(tensor_pick_t){.temperature = 3, .top_k = k}, NULL, 0);
        for (uint32_t j = 0; token >= 0 && j < many; j++)
        {
            larger += tensor_data(l)[j] > tensor_data(l)[token];
        }
        ok = token >= 0 && larger < k;
        tensor_pool_rewind(pool, used);
    }
    check("pick: top_k of many", ok);
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(8 << 20);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);

    tensor_t *table = tensor_mat(pool, 3, 2, (float[]){1, 2, 3, 4, 5, 6});
    tensor_t *t = tensor_gather(pool, table, tensor_create_int32(pool, (uint32_t[]){2, 2, 0}, (int32_t[]){2, 0, 2, 1}));
    check("gather", t && tensor_ndims(t) == 3 && tensor_dim(t, 2) == 2 &&
                        memcmp(tensor_data(t), (float[]){5, 6, 1, 2, 5, 6, 3, 4}, 8 * sizeof(float)) == 0);
    check("gather: index too large", tensor_gather(pool, table, tensor_create_int32(pool, (uint32_t[]){1, 0}, (int32_t[]){3})) == NULL);
    check("gather: index negative", tensor_gather(pool, table, tensor_create_int32(pool, (uint32_t[]){1, 0}, (int32_t[]){-1})) == NULL);
    check("gather: float32 indices", tensor_gather(pool, table, tensor_vec(pool, 1, NULL)) == NULL);

    // At temperature 0.5 each probability is squared, then scaled to add to 1
    check("sample: temperature 1", sampled(pool, rng, 1, (float[]){0.2f, 0.3f, 0.5f}));
    check("sample: temperature 0.5", sampled(pool, rng, 0.5f, (float[]){0.04f / 0.38f, 0.09f / 0.38f, 0.25f / 0.38f}));
    check("sample: tiny temperature", sampled(pool, rng, 1e-39f, (float[]){0, 0, 1}));
    check("sample: huge temperature", sampled(pool, rng, 1e30f, (float[]){1 / 3.0f, 1 / 3.0f, 1 / 3.0f}));
    check("sample: temperature 0", sampled(pool, rng, 0, (float[]){0, 0, 1}));
    check("sample: negative temperature", tensor_sample(pool, rng, table, -1) == NULL);

    test_pick(pool, rng);

    // Leaving out a row gives the same loss as not having it
    tensor_t *all = tensor_cross_entropy(pool, table, tensor_create_int32(pool, (uint32_t[]){3, 0}, (int32_t[]){0, TENSOR_IGNORE, TENSOR_IGNORE}));
    tensor_t *one = tensor_cross_entropy(pool, tensor_slice(pool, table, 0, 1), tensor_create_int32(pool, (uint32_t[]){1, 0}, (int32_t[]){0}));
    check("cross_entropy: ignored rows", all && one && tensor_item(all) == tensor_item(one) && tensor_item(one) > 0);
    tensor_t *z = tensor_param(pool, tensor_mat(pool, 1, 2, (float[]){1, 2}));
    tensor_t *none = tensor_cross_entropy(pool, z, tensor_create_int32(pool, (uint32_t[]){1, 0}, (int32_t[]){TENSOR_IGNORE}));
    check("cross_entropy: every row ignored", tensor_backward(none) && tensor_item(none) == 0 && tensor_grad(z)[0] == 0);
    check("cross_entropy: other negative labels", tensor_cross_entropy(pool, z, tensor_create_int32(pool, (uint32_t[]){1, 0}, (int32_t[]){-2})) == NULL);

    // The better one is 1 ahead, where it was 0.5
    tensor_t *better = tensor_mat(pool, 1, 1, (float[]){-1}), *worse = tensor_mat(pool, 1, 1, (float[]){-2});
    tensor_t *prefer = tensor_prefer(pool, better, worse, 0.5f, 2);
    check("prefer", prefer && fabsf(tensor_item(prefer) - logf(1 + expf(-1))) < 1e-6f && fabsf(tensor_item(tensor_prefer(pool, better, worse, 1, 2)) - logf(2)) < 1e-6f);
    check("prefer: beta out of range", tensor_prefer(pool, better, worse, 0, 0) == NULL && tensor_prefer(pool, better, worse, 0, -1) == NULL && tensor_prefer(pool, better, worse, 0, NAN) == NULL &&
                                           tensor_prefer(pool, better, worse, 0, INFINITY) == NULL && tensor_prefer(pool, better, worse, NAN, 1) == NULL);

    nn_t *net = nn_create(pool, rng);
    nn_embedding(net, 5, 4, 3);
    nn_linear(net, 12, 2);
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){2, 3, 0}, (int32_t[]){0, 4, 4, 1, 2, 3});
    tensor_t *want = nn_forward(pool, net, x);
    check("embedding", want && tensor_dim(want, 0) == 2 && tensor_dim(want, 1) == 2);
    check("embedding: wrong length", nn_forward(pool, net, tensor_create_int32(pool, (uint32_t[]){3, 2, 0}, NULL)) == NULL);
    nn_t *loaded = nn_save(net, PATH) ? nn_load(pool, NULL, PATH) : NULL;
    tensor_t *got = nn_forward(pool, loaded, x);
    check("embedding: save and load", want && got && memcmp(tensor_data(want), tensor_data(got), 4 * sizeof(float)) == 0);
    remove(PATH);

    // Character 3 isn't in the input, so its row gets no gradient
    tensor_backward(tensor_sum(pool, nn_forward_train(pool, net, tensor_create_int32(pool, (uint32_t[]){1, 3, 0}, (int32_t[]){0, 1, 2}))));
    const float *g = tensor_grad(nn_weight(net, 0));
    check("embedding: only rows used get a gradient", g[0] != 0 && g[2 * 4] != 0 && g[3 * 4] == 0 && g[4 * 4] == 0);

    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
