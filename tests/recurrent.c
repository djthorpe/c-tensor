// Checks the recurrent layers, nn_rnn and nn_gru, against the same formulas
// written as plain loops. The weights are read back from a saved file.

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>

#define PATH "recurrent_test.gguf"
#define IN 3
#define HIDDEN 4
#define BATCH 2
#define STEPS 5

static int failures = 0;

static void check(const char *layer, const char *name, bool ok)
{
    printf("%s %s: %s\n", ok ? "ok  " : "FAIL", layer, name);
    failures += !ok;
}

typedef void (*layer_fn)(nn_t *, uint32_t, uint32_t);

static const float *saved(tensor_gguf_t *file, const char *prefix, const char *what)
{
    char name[64];
    snprintf(name, sizeof(name), "layer.0.%s%s", prefix, what);
    tensor_t *t = tensor_gguf_get(file, name);
    return t ? tensor_data(t) : NULL;
}

// out = x . W + h . U + b, for one example
static bool sum(tensor_gguf_t *file, const char *prefix, const float x[IN], const float h[HIDDEN], float out[HIDDEN])
{
    const float *w = saved(file, prefix, "weight"), *u = saved(file, prefix, "memory"), *b = saved(file, prefix, "bias");
    if (w == NULL || u == NULL || b == NULL)
    {
        return false;
    }
    for (int j = 0; j < HIDDEN; j++)
    {
        out[j] = b[j];
        for (int i = 0; i < IN; i++)
        {
            out[j] += x[i] * w[i * HIDDEN + j];
        }
        for (int i = 0; i < HIDDEN; i++)
        {
            out[j] += h[i] * u[i * HIDDEN + j];
        }
    }
    return true;
}

// Update h for one example
static bool expected(tensor_gguf_t *file, bool gru, const float x[IN], float h[HIDDEN])
{
    float keep[HIDDEN] = {0}, reset[HIDDEN], new[HIDDEN], old[HIDDEN];
    memcpy(old, h, sizeof(old));
    if (gru)
    {
        if (!sum(file, "keep.", x, h, keep) || !sum(file, "reset.", x, h, reset))
        {
            return false;
        }
        for (int j = 0; j < HIDDEN; j++)
        {
            keep[j] = 1 / (1 + expf(-keep[j]));
            old[j] = h[j] / (1 + expf(-reset[j]));
        }
    }
    if (!sum(file, "", x, old, new))
    {
        return false;
    }
    for (int j = 0; j < HIDDEN; j++)
    {
        h[j] = keep[j] * h[j] + (1 - keep[j]) * tanhf(new[j]);
    }
    return true;
}

// Run the first steps of a sequence, and return the sum of the last output
static tensor_t *run(tensor_pool_t *pool, nn_t *net, tensor_t *x, uint32_t steps)
{
    nn_state_t state = {0};
    tensor_t *y = NULL;
    for (uint32_t t = 0; t < steps; t++)
    {
        y = nn_forward_step_train(pool, net, tensor_reshape(pool, tensor_slice(pool, x, t, 1), (uint32_t[]){BATCH, IN, 0}), &state);
    }
    return tensor_sum(pool, y);
}

// Return true if every value in every weight and bias differs between two saved
// files, or if want is false, if none does
static bool changed(tensor_gguf_t *a, tensor_gguf_t *b, bool gru, bool want)
{
    const char *prefixes[] = {"", "keep.", "reset."}, *whats[] = {"weight", "memory", "bias"};
    const int sizes[] = {IN * HIDDEN, HIDDEN * HIDDEN, HIDDEN};
    for (int i = 0; i < (gru ? 3 : 1); i++)
    {
        for (int j = 0; j < 3; j++)
        {
            const float *x = a ? saved(a, prefixes[i], whats[j]) : NULL, *y = b ? saved(b, prefixes[i], whats[j]) : NULL;
            for (int k = 0; k < sizes[j]; k++)
            {
                if (x == NULL || y == NULL || (x[k] != y[k]) != want)
                {
                    printf("     %s%s [%d]\n", prefixes[i], whats[j], k);
                    return false;
                }
            }
        }
    }
    return true;
}

static void test(const char *name, layer_fn layer, bool gru)
{
    tensor_pool_t *pool = tensor_pool_create(8 << 20);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 3);
    nn_t *net = nn_create(pool, rng);
    layer(net, IN, HIDDEN);
    tensor_t *x = tensor_param(pool, tensor_randn(pool, rng, (uint32_t[]){STEPS, BATCH, IN, 0}, 1));

    // One training step, which also means that the biases aren't zero below.
    // Adam's first step moves every value which has a gradient, so a weight it
    // missed would show. It should clear the gradients too, so that a step of
    // plain gradient descent straight after it changes nothing.
    tensor_gguf_t *before = nn_save(net, PATH) ? tensor_gguf_read(pool, PATH) : NULL;
    check(name, "trains", tensor_backward(run(pool, net, x, STEPS)) && nn_adam(net, 0.1f) && nn_save(net, PATH));
    tensor_gguf_t *file = tensor_gguf_read(pool, PATH);
    check(name, "every weight is trained", changed(before, file, gru, true));
    nn_sgd(net, 1);
    tensor_gguf_t *cleared = nn_save(net, PATH) ? tensor_gguf_read(pool, PATH) : NULL;
    check(name, "every gradient is cleared", changed(file, cleared, gru, false));

    nn_state_t state = {0};
    float want[BATCH][HIDDEN] = {0};
    bool ok = file != NULL;
    for (uint32_t t = 0; ok && t < STEPS; t++)
    {
        tensor_t *y = nn_forward_step_train(pool, net, tensor_reshape(pool, tensor_slice(pool, x, t, 1), (uint32_t[]){BATCH, IN, 0}), &state);
        ok = y != NULL && y == state.h[0];
        for (int i = 0; ok && i < BATCH; i++)
        {
            ok = expected(file, gru, tensor_data(x) + (t * BATCH + i) * IN, want[i]);
            for (int j = 0; ok && j < HIDDEN; j++)
            {
                ok = fabsf(tensor_data(y)[i * HIDDEN + j] - want[i][j]) < 1e-5f;
            }
        }
    }
    check(name, "same as the formula", ok);

    // Nudge each input: the gradient has to come back through the steps
    tensor_zero_grad(x);
    float worst = 0, first = 0;
    ok = tensor_backward(run(pool, net, x, STEPS));
    for (uint32_t i = 0; ok && i < tensor_nelems(x); i++)
    {
        float value = tensor_data(x)[i];
        tensor_data(x)[i] = value + 1e-2f;
        float up = tensor_item(run(pool, net, x, STEPS));
        tensor_data(x)[i] = value - 1e-2f;
        float down = tensor_item(run(pool, net, x, STEPS));
        tensor_data(x)[i] = value;
        float err = fabsf((up - down) / 2e-2f - tensor_grad(x)[i]);
        ok = isfinite(err); // fmaxf would ignore NAN
        worst = fmaxf(worst, err);
        first += i < BATCH * IN ? fabsf(tensor_grad(x)[i]) : 0;
    }
    check(name, "gradient of every step", ok && worst < 1e-2f && first > 0);

    nn_t *loaded = nn_load(pool, NULL, PATH);
    check(name, "save and load", loaded && tensor_item(run(pool, net, x, STEPS)) == tensor_item(run(pool, loaded, x, STEPS)));
    remove(PATH);

    // Mistakes
    tensor_t *h = state.h[0];
    check(name, "nn_forward needs a memory", nn_forward(pool, net, tensor_mat(pool, BATCH, IN, NULL)) == NULL);
    check(name, "memory for another batch size", nn_forward_step(pool, net, tensor_mat(pool, 1, IN, NULL), &state) == NULL && state.h[0] == h);
    nn_t *wrong = nn_create(pool, rng);
    nn_linear(wrong, 2, IN + 1);
    layer(wrong, IN, HIDDEN);
    check(name, "wrong number of inputs", nn_forward_step(pool, wrong, tensor_mat(pool, 1, 2, NULL), &(nn_state_t){0}) == NULL);

    // Two recurrent layers, each with its own memory
    nn_t *two = nn_create(pool, rng);
    layer(two, IN, HIDDEN);
    layer(two, HIDDEN, 2);
    nn_dropout(two, 0.5f);
    nn_state_t both = {0};
    tensor_t *y = nn_forward_step_train(pool, two, tensor_mat(pool, BATCH, IN, NULL), &both);
    check(name, "two layers", y && both.h[0] && both.h[1] && tensor_dim(both.h[0], 1) == HIDDEN && tensor_dim(both.h[1], 1) == 2 && both.h[2] == NULL);

    nn_zero_grad(net);
    check(name, "zero the gradients", tensor_grad(nn_weight(net, 0))[0] == 0);
    tensor_pool_destroy(pool);
}

int main(void)
{
    test("rnn", nn_rnn, false);
    test("gru", nn_gru, true);
    return failures ? 1 : 0;
}
