// Make up new names with a small GPT, built from layers: the same network that
// examples/names_attention writes out by hand. It can also finish a name, given
// how it starts.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "../names/names.h"

#define WIDTH 28     // Numbers for each token, all the way through
#define HEADS 2      // Each looks for something different
#define LAYERS 2
#define LENGTH (NAMES_MAX + 1) // Most positions: the start, then every letter
#define EPOCHS 20
#define BATCH 32     // Names
#define LEARNING_RATE 0.006f // At the start. It falls to zero by the end

#define SHOW 8       // Names to print each time
#define GENERATE 1000

static nn_t *create(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *net = nn_create(pool, rng);
    nn_tokens(net, NAMES_CHARS, WIDTH, LENGTH);
    for (int i = 0; i < LAYERS; i++)
    {
        nn_transformer(net, WIDTH, HEADS);
    }
    nn_layernorm(net, WIDTH);
    nn_linear(net, WIDTH, NAMES_CHARS);
    return net;
}

// Read n names, all at once, and return the mean loss over all their
// characters. Sets nchars to how many there were.
static tensor_t *names_loss(tensor_pool_t *pool, nn_t *net, const names_t *list, uint32_t start, uint32_t n, bool train, uint32_t *nchars)
{
    tensor_t *x, *y;
    if (!names_batch(pool, list, start, n, &x, &y))
    {
        return NULL;
    }
    uint32_t total = tensor_nelems(y);
    *nchars = 0;
    for (uint32_t i = 0; i < total; i++)
    {
        *nchars += tensor_data_int32(y)[i] != TENSOR_IGNORE;
    }

    // The batch has a name in each column, but the network reads rows
    x = tensor_transpose(pool, x, 0, 1);
    y = tensor_transpose(pool, y, 0, 1);
    tensor_t *logits = train ? nn_forward_train(pool, net, x) : nn_forward(pool, net, x);
    return tensor_cross_entropy(pool, tensor_reshape(pool, logits, (uint32_t[]){total, NAMES_CHARS, 0}),
                                tensor_reshape(pool, y, (uint32_t[]){total, 0}));
}

// Go through a list in batches, and return the mean loss over all its
// characters, or NAN on error. Trains the network, unless the learning rates
// are zero: it goes from lr at the start to next at the end.
static float epoch(tensor_pool_t *pool, nn_t *net, const names_t *list, float lr, float next)
{
    double total = 0;
    uint32_t seen = 0, nchars;
    for (uint32_t i = 0; i < list->count; i += BATCH)
    {
        tensor_pool_zero(pool);
        uint32_t n = list->count - i < BATCH ? list->count - i : BATCH;
        tensor_t *loss = names_loss(pool, net, list, i, n, lr > 0, &nchars);
        float rate = lr + (next - lr) * i / list->count;
        if (loss == NULL || (lr > 0 && (!tensor_backward(loss) || !nn_adam(net, rate))))
        {
            return NAN;
        }
        total += (double)tensor_item(loss) * nchars;
        seen += nchars;
    }
    return (float)(total / seen);
}

// Make up a name which starts with some letters, or with any if there are none.
// One which gets too long is cut off.
static bool generate(tensor_pool_t *pool, nn_t *net, const char *start, float temperature, char name[NAMES_MAX + 1])
{
    tensor_pool_zero(pool);
    int32_t tokens[LENGTH] = {NAMES_EDGE};
    uint32_t n = 1;
    for (; *start != 0 && n < LENGTH; start++)
    {
        tokens[n++] = names_number(*start);
    }
    n = nn_generate(pool, net, NULL, tokens, n, LENGTH, NAMES_EDGE, &(tensor_pick_t){.temperature = temperature});
    for (uint32_t i = 1; i < n; i++)
    {
        name[i - 1] = names_letter(tokens[i]);
    }
    name[n > 0 ? n - 1 : 0] = 0;
    return n > 0;
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "usage: %s <file of names>\n", argv[0]);
        return EXIT_FAILURE;
    }
    tensor_pool_t *params = tensor_pool_create(8 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create(128 * 1024 * 1024);
    if (params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);
    names_t train, test;
    if (!names_load(params, argv[1], &train, &test))
    {
        return EXIT_FAILURE;
    }
    nn_t *net = create(params, rng);
    nn_print(net);
    printf("\n");

    float test_loss = 0;
    for (int e = 1; e <= EPOCHS; e++)
    {
        names_shuffle(&train, rng);
        // Big steps at first, then smaller ones to settle
        float lr = LEARNING_RATE * (EPOCHS - e + 1) / EPOCHS, next = LEARNING_RATE * (EPOCHS - e) / EPOCHS;
        float loss = epoch(step, net, &train, lr, next);
        test_loss = epoch(step, net, &test, 0, 0);
        if (isnan(loss) || isnan(test_loss))
        {
            fprintf(stderr, "training failed\n");
            return EXIT_FAILURE;
        }
        printf("epoch %2d  train loss %.3f  test loss %.3f\n", e, loss, test_loss);
        fflush(stdout);
    }

    // Make up whole names
    char name[NAMES_MAX + 1];
    printf("\nNew names:\n ");
    uint32_t real = 0;
    for (int i = 0; i < GENERATE; i++)
    {
        if (!generate(step, net, "", 1, name))
        {
            fprintf(stderr, "generating failed\n");
            return EXIT_FAILURE;
        }
        if (i < SHOW)
        {
            printf(" %s", name);
        }
        real += names_contain(&train, name) || names_contain(&test, name);
    }
    printf("\n  %.0f%% of %d are in the list of real names\n\n", 100.0f * real / GENERATE, GENERATE);

    // Finish names which have been started
    const char *starts[] = {"ch", "mar", "jo", "xa"};
    for (int s = 0; s < 4; s++)
    {
        printf("Starting with \"%s\":\n ", starts[s]);
        for (int i = 0; i < SHOW; i++)
        {
            if (!generate(step, net, starts[s], 1, name))
            {
                fprintf(stderr, "generating failed\n");
                return EXIT_FAILURE;
            }
            printf(" %s", name);
        }
        printf("\n");
    }

    // Fail if the network learned badly
    float baseline = names_baseline(&train, &test);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return test_loss < baseline - 0.5f ? EXIT_SUCCESS : EXIT_FAILURE;
}
