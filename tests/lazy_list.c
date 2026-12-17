// Checks that running operations later gives exactly the same numbers

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../src/kernel/metal/kernels.h"

static int failures;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

#define STEPS 4
#define ROWS 6

typedef tensor_t *(*build_t)(tensor_pool_t *pool, nn_t *net);

// A GPT, with every kind of layer it can have
static void gpt_create(nn_t *net)
{
    nn_tokens(net, 11, 8, 5);
    nn_dropout(net, 0.2f);
    nn_transformer(net, 8, 2);
    nn_transformer(net, 8, 2);
    nn_layernorm(net, 8);
    nn_linear(net, 8, 11);
}

static tensor_t *gpt_loss(tensor_pool_t *pool, nn_t *net)
{
    int32_t x[ROWS * 5], y[ROWS * 5];
    for (int i = 0; i < ROWS * 5; i++)
    {
        x[i] = i * 7 % 11;
        y[i] = i % 4 == 0 ? TENSOR_IGNORE : (i + 1) * 7 % 11;
    }
    tensor_t *logits = nn_forward_train(pool, net, tensor_create_int32(pool, (uint32_t[]){ROWS, 5, 0}, x));
    return tensor_cross_entropy(pool, tensor_reshape(pool, logits, (uint32_t[]){ROWS * 5, 11, 0}),
                                tensor_create_int32(pool, (uint32_t[]){ROWS * 5, 0}, y));
}

// The same as GPT-2 is, where the table of tokens is used at both ends
static void gpt2_create(nn_t *net)
{
    nn_tokens(net, 11, 8, 5);
    nn_transformer_with(net, 8, 2, NN_ATTENTION_BIAS | NN_THINK_GELU);
    nn_gelu(net);
    nn_layernorm(net, 8);
    nn_scores(net);
}

// Images, and the operations which the GPT doesn't use
static void conv_create(nn_t *net)
{
    nn_image(net, 6, 6, 1);
    nn_conv2d(net, 1, 4, 3);
    nn_relu(net);
    nn_maxpool2d(net, 2);
    nn_flatten(net);
    nn_linear(net, 36, 7);
    nn_tanh(net);
    nn_linear(net, 7, 3);
    nn_sigmoid(net);
}

static tensor_t *conv_loss(tensor_pool_t *pool, nn_t *net)
{
    tensor_t *x = tensor_mat(pool, ROWS, 36, NULL), *target = tensor_mat(pool, ROWS, 3, NULL);
    for (uint32_t i = 0; i < ROWS * 36; i++)
    {
        tensor_data(x)[i] = sinf((float)i);
    }
    tensor_data(target)[4] = 1;
    tensor_t *y = nn_forward_train(pool, net, x);

    // y is used several times, and some of it through a view
    tensor_t *row = tensor_reshape(pool, tensor_slice(pool, y, 1, 1), (uint32_t[]){3, 0});
    tensor_t *extra = tensor_mean(pool, tensor_mul(pool, y, tensor_sub(pool, y, row)));
    tensor_t *part = tensor_sum(pool, tensor_slice(pool, y, 2, 2));
    return tensor_add(pool, tensor_mse(pool, y, target), tensor_mul(pool, extra, part));
}

// Reads one position at a time, with the same weights
static void gru_create(nn_t *net)
{
    nn_linear(net, 3, 5);
    nn_gru(net, 5, 6);
    nn_rnn(net, 6, 4);
    nn_linear(net, 4, 3);
}

static tensor_t *gru_loss(tensor_pool_t *pool, nn_t *net)
{
    nn_state_t state = {0};
    tensor_t *loss = tensor_scalar(pool, 0);
    for (int i = 0; i < 4; i++)
    {
        tensor_t *x = tensor_mat(pool, ROWS, 3, NULL);
        tensor_t *labels = tensor_create_int32(pool, (uint32_t[]){ROWS, 0}, NULL);
        for (uint32_t j = 0; j < ROWS * 3; j++)
        {
            tensor_data(x)[j] = cosf((float)(i * 20 + j));
        }
        tensor_data_int32(labels)[i] = 2;
        loss = tensor_add(pool, loss, tensor_cross_entropy(pool, nn_forward_step_train(pool, net, x, &state), labels));
    }
    return loss;
}

// Train for a few steps. Sets the loss at each, and how much memory it took.
// These networks are too small to be worth a batch, so start one here.
static bool train(void (*create)(nn_t *), build_t build, uint32_t flags, float losses[STEPS], size_t *used)
{
    tensor_pool_t *params = tensor_pool_create(1 << 20), *step = tensor_pool_create(4 << 20);
    nn_t *net = nn_create(params, tensor_math_rand_generator_create(params, 1));
    create(net);
    tensor_pool_lazy(step, flags);
    bool ok = true;
    for (int i = 0; ok && i < STEPS; i++)
    {
        tensor_pool_zero(step);
        tensor_t *loss = build(step, net);
        if (flags & TENSOR_LAZY_BATCH)
        {
            metal_begin();
        }
        ok = tensor_backward(loss);
        metal_end();
        ok = ok && nn_clip_grad(net, 1) > 0 && nn_adam(net, 0.01f);
        losses[i] = ok ? tensor_item(loss) : NAN;
        *used = tensor_pool_used(step);
    }
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return ok;
}

static void test_training(const char *name, void (*create)(nn_t *), build_t build)
{
    float now[STEPS], list[STEPS], reuse[STEPS], checked[STEPS], batch[STEPS];
    size_t used[5];
    bool ok = train(create, build, 0, now, &used[0]) &&
              train(create, build, TENSOR_LAZY_LIST, list, &used[1]) &&
              train(create, build, TENSOR_LAZY_REUSE, reuse, &used[2]) &&
              train(create, build, TENSOR_LAZY_REUSE | TENSOR_LAZY_CHECK, checked, &used[3]) &&
              train(create, build, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH, batch, &used[4]);

    // Exactly the same, as the same sums are done in the same order
    char text[128];
    snprintf(text, sizeof(text), "%s: the same from a list", name);
    check(text, ok && memcmp(now, list, sizeof(now)) == 0 && now[STEPS - 1] < now[0]);
    snprintf(text, sizeof(text), "%s: the same when memory is reused", name);
    check(text, ok && memcmp(now, reuse, sizeof(now)) == 0);
    snprintf(text, sizeof(text), "%s: nothing is read after its last use", name);
    check(text, ok && memcmp(now, checked, sizeof(now)) == 0);

    // The GPU rounds differently, and each step starts from the one before
    float worst = 0;
    for (int i = 0; ok && i < STEPS; i++)
    {
        worst = fmaxf(worst, fabsf(now[i] - batch[i]));
        ok = isfinite(batch[i]);
    }
    snprintf(text, sizeof(text), "%s: nearly the same in batches (within %g)", name, worst);
    check(text, ok && worst < 1e-4f);
    snprintf(text, sizeof(text), "%s: less memory (%zu, %zu and %zu KB)", name, used[0] / 1024, used[1] / 1024, used[2] / 1024);
    check(text, used[2] < used[0]);
}

// Run a list, forwards only or backwards too, in a batch if there should be one
static bool run_list(uint32_t flags, bool back, tensor_t *t)
{
    if (flags & TENSOR_LAZY_BATCH)
    {
        metal_begin();
    }
    bool ok = back ? tensor_backward(t) : tensor_run(t);
    metal_end();
    return ok;
}

// Mixing tensors which have values with those which are waiting for them. Every
// answer is small enough to work out by hand.
static void test_mixing(uint32_t flags)
{
    tensor_pool_t *now = tensor_pool_create(64 * 1024), *later = tensor_pool_create(64 * 1024);
    tensor_pool_lazy(later, flags);
    tensor_t *p = tensor_param(now, tensor_vec(now, 3, (float[]){1, 2, 3}));

    // The loss is a view, so only one of the gradients it passes on isn't zero.
    // The first list leaves other numbers behind in the memory.
    tensor_t *other = tensor_vec(now, 4000, NULL);
    for (int i = 0; i < 4000; i++)
    {
        tensor_data(other)[i] = 7;
    }
    size_t used = tensor_pool_used(later);
    run_list(flags, false, tensor_add(later, other, other));
    tensor_pool_rewind(later, used);
    tensor_t *loss = tensor_slice(later, tensor_mul(later, p, p), 1, 1);
    const float *grad = tensor_grad(p);
    check("a view as the loss", run_list(flags, true, loss) && tensor_item(loss) == 4 && grad[0] == 0 && grad[1] == 4 && grad[2] == 0);

    // Part of the sum ran straight away, and the rest is in a list
    tensor_zero_grad(p);
    loss = tensor_sum(later, tensor_mul(now, p, p));
    check("backwards into what ran straight away", run_list(flags, true, loss) && grad[0] == 2 && grad[1] == 4 && grad[2] == 6);

    // Changing the numbers of the rows, or the labels, after they've been checked
    tensor_t *m = tensor_mat(now, 2, 2, (float[]){1, 2, 3, 4});
    tensor_t *index = tensor_create_int32(now, (uint32_t[]){1, 0}, (int32_t[]){1});
    tensor_t *row = tensor_keep(tensor_gather(later, m, index));
    loss = tensor_cross_entropy(later, row, index);
    tensor_data_int32(index)[0] = 1000000;
    check("changing the labels before it's run", run_list(flags, false, loss) && tensor_data(row)[0] == 3 && fabsf(tensor_item(loss) - 0.313262f) < 1e-5f);

    // A result without gradients can become a parameter
    tensor_t *q = tensor_param(now, tensor_relu(now, tensor_vec(now, 2, (float[]){-1, 2})));
    check("a result as a parameter", run_list(flags, true, tensor_sum(now, tensor_mul(now, q, q))) && tensor_grad(q)[0] == 0 && tensor_grad(q)[1] == 4);

    // A result kept from an earlier list is a plain input to the next one, so its
    // own gradients stay as they were
    tensor_zero_grad(p);
    tensor_t *k = tensor_keep(tensor_mul(later, p, p));
    bool ok = run_list(flags, true, tensor_sum(later, k)) && tensor_grad(k)[0] == 1;
    tensor_zero_grad(p);
    ok = ok && run_list(flags, true, tensor_sum(later, tensor_mul(later, k, tensor_relu(later, p))));
    check("a result kept from an earlier list", ok && grad[0] == 1 && grad[1] == 4 && grad[2] == 9 && tensor_grad(k)[0] == 1 && tensor_grad(k)[2] == 1);
    tensor_pool_destroy(later);
    tensor_pool_destroy(now);
}

int main(void)
{
    test_mixing(TENSOR_LAZY_REUSE);
    test_mixing(TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);
    test_training("GPT", gpt_create, gpt_loss);
    test_training("GPT-2", gpt2_create, gpt_loss);
    test_training("images", conv_create, conv_loss);
    test_training("recurrent", gru_create, gru_loss);

    tensor_pool_t *pool = tensor_pool_create(64 * 1024);
    check("off at first", tensor_pool_lazy(pool, TENSOR_LAZY_REUSE) == 0);

    // Only what's asked for is kept
    tensor_t *x = tensor_vec(pool, 3, (float[]){1, -2, 3});
    tensor_t *a = tensor_mul(pool, x, x), *b = tensor_keep(tensor_add(pool, a, x)), *c = tensor_relu(pool, b), *d = tensor_sum(pool, c);
    check("no values before it's run", tensor_data(a) == NULL && isnan(tensor_item(d)) && tensor_nelems(c) == 3);
    check("run", tensor_run(d) && tensor_item(d) == 16 && tensor_run(d));
    check("what's kept", tensor_data(b)[1] == 2 && tensor_data(b)[2] == 12);
    check("what isn't", tensor_data(a) == NULL && tensor_data(c) == NULL && tensor_add(pool, a, x) == NULL);

    // Results which were kept are like any other input to the next list
    d = tensor_sum(pool, tensor_slice(pool, b, 1, 2));
    check("a second list", tensor_run(d) && tensor_item(d) == 14);

    // Gradients are kept too
    tensor_t *p = tensor_param(pool, tensor_vec(pool, 3, (float[]){1, 2, 3}));
    a = tensor_keep(tensor_mul(pool, p, p));
    d = tensor_sum(pool, tensor_mul(pool, a, a));
    check("gradients", tensor_backward(d) && tensor_item(d) == 98 && tensor_grad(a)[2] == 18 && tensor_grad(p)[2] == 108);
    check("can't go back twice", !tensor_backward(d));

    // A view of a result, which is all that's kept of it
    a = tensor_slice(pool, tensor_mul(pool, x, x), 2, 1);
    check("a view", tensor_run(a) && tensor_item(a) == 9);

    // Picking numbers needs values
    tensor_t *m = tensor_relu(pool, tensor_mat(pool, 2, 2, (float[]){1, 2, 4, 3}));
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    check("picking before it's run", tensor_argmax(pool, m) == NULL && tensor_sample(pool, rng, m, 1) == NULL);
    check("picking", tensor_run(m) && tensor_data_int32(tensor_argmax(pool, m))[1] == 0 && tensor_sample(pool, rng, m, 1) != NULL);

    // An operation in another pool can't wait for this one
    tensor_t *waiting = tensor_relu(pool, x);
    tensor_pool_t *other = tensor_pool_create(4096);
    check("another pool", tensor_relu(other, waiting) == NULL && tensor_relu(other, x) != NULL);

    // Using a network, without training it. Writing always runs straight away.
    tensor_pool_t *params = tensor_pool_create(1 << 20), *work = tensor_pool_create(1 << 20);
    nn_t *net = nn_create(params, tensor_math_rand_generator_create(params, 1));
    gpt_create(net);
    int32_t tokens[2][6] = {{1, 2}, {1, 2}};
    tensor_t *input = tensor_create_int32(params, (uint32_t[]){1, 2, 0}, tokens[0]);
    tensor_t *now = nn_forward(work, net, input);
    uint32_t n = nn_generate(work, net, NULL, tokens[0], 2, 6, -1, NULL);
    tensor_pool_lazy(work, TENSOR_LAZY_REUSE);
    tensor_t *later = nn_forward(work, net, input);
    check("using a network", tensor_run(later) && memcmp(tensor_data(now), tensor_data(later), 22 * sizeof(float)) == 0);
    n += nn_generate(work, net, nn_memory_create(params, net), tokens[1], 2, 6, -1, NULL);
    check("writing", n == 12 && memcmp(tokens[0], tokens[1], sizeof(tokens[0])) == 0 && tensor_pool_lazy(work, 0) == TENSOR_LAZY_REUSE);
    tensor_pool_destroy(work);
    tensor_pool_destroy(params);

    // Freeing memory takes tensors off the list
    size_t used = tensor_pool_used(pool);
    tensor_relu(pool, waiting);
    tensor_pool_rewind(pool, used);
    check("rewind", tensor_run(waiting) && tensor_data(waiting)[2] == 3);

    // There's room for the shapes, but not for the values
    tensor_pool_zero(other);
    tensor_pool_lazy(other, TENSOR_LAZY_REUSE);
    tensor_pool_zero(pool);
    x = tensor_vec(pool, 1000, NULL);
    check("out of memory", !tensor_run(tensor_relu(other, x)));
    tensor_pool_destroy(other);
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
