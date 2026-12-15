// Make up new names with a recurrent neural network (RNN).
//
// The network in examples/names sees the last three characters. This one reads
// a name from the start, one character at a time, and keeps a memory of what
// it has read. The network is written out by hand, as in examples/xor, to show
// how the memory is passed along.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/tensor.h>
#include "../names/names.h"

#define EMBEDDING 16 // Numbers for each character
#define HIDDEN 128   // Numbers in the memory
#define EPOCHS 10
#define BATCH 32     // Names
#define LEARNING_RATE 0.002f

#define SHOW 8       // Names to print at each temperature
#define GENERATE 1000
#define TRACE 8       // Length of the names used to look at gradients
#define TRACE_MAX 100 // Names to use, at most

#define PARAMS 6      // Tensors to train

// The weights. There's one set, used for every character.
typedef struct
{
    tensor_t *embedding; // [NAMES_CHARS, EMBEDDING]
    tensor_t *wx;        // [EMBEDDING, HIDDEN], from the character
    tensor_t *wh;        // [HIDDEN, HIDDEN], from the memory
    tensor_t *bh;        // [HIDDEN]
    tensor_t *wy;        // [HIDDEN, NAMES_CHARS], to the logits
    tensor_t *by;        // [NAMES_CHARS]

    tensor_t *params[PARAMS]; // All of the above, for the optimiser
} rnn_t;

static tensor_t *weights(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, uint32_t in, uint32_t out, float stddev)
{
    return tensor_param(pool, tensor_randn(pool, rng, (uint32_t[]){in, out, 0}, stddev));
}

// Returns false if the pool is full
static bool rnn_create(rnn_t *rnn, tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    rnn->embedding = weights(pool, rng, NAMES_CHARS, EMBEDDING, 1);
    rnn->wx = weights(pool, rng, EMBEDDING, HIDDEN, 1 / sqrtf(EMBEDDING));
    rnn->wh = weights(pool, rng, HIDDEN, HIDDEN, 1 / sqrtf(HIDDEN));
    rnn->bh = tensor_param(pool, tensor_vec(pool, HIDDEN, NULL));
    rnn->wy = weights(pool, rng, HIDDEN, NAMES_CHARS, 1 / sqrtf(HIDDEN));
    rnn->by = tensor_param(pool, tensor_vec(pool, NAMES_CHARS, NULL));

    tensor_t *params[PARAMS] = {rnn->embedding, rnn->wx, rnn->wh, rnn->bh, rnn->wy, rnn->by};
    for (int i = 0; i < PARAMS; i++)
    {
        if (params[i] == NULL)
        {
            return false;
        }
        rnn->params[i] = params[i];
    }
    return true;
}

// Read one character of each name, and return the new memory:
//   h' = tanh(x . wx + h . wh + bh)
static tensor_t *rnn_step(tensor_pool_t *pool, const rnn_t *rnn, tensor_t *chars, tensor_t *h)
{
    tensor_t *x = tensor_gather(pool, rnn->embedding, chars);
    tensor_t *sum = tensor_add(pool, tensor_matmul(pool, x, rnn->wx), tensor_matmul(pool, h, rnn->wh));
    return tensor_tanh(pool, tensor_add(pool, sum, rnn->bh));
}

// Predict the next character from the memory
static tensor_t *rnn_logits(tensor_pool_t *pool, const rnn_t *rnn, tensor_t *h)
{
    return tensor_add(pool, tensor_matmul(pool, h, rnn->wy), rnn->by);
}

// Read n names, and return the mean loss over all their characters. Sets
// nchars to how many there were.
static tensor_t *rnn_loss(tensor_pool_t *pool, const rnn_t *rnn, const names_t *list, uint32_t start, uint32_t n, uint32_t *nchars)
{
    tensor_t *x, *y;
    if (!names_batch(pool, list, start, n, &x, &y))
    {
        return NULL;
    }
    const int32_t *next = tensor_data_int32(y);
    *nchars = 0;
    for (uint32_t i = 0; i < tensor_nelems(y); i++)
    {
        *nchars += next[i] != TENSOR_IGNORE;
    }

    tensor_t *h = tensor_mat(pool, n, HIDDEN, NULL); // The memory starts empty
    tensor_t *loss = tensor_scalar(pool, 0);
    for (uint32_t t = 0; t < tensor_dim(x, 0); t++)
    {
        // Row t is the character at that position in every name
        tensor_t *chars = tensor_reshape(pool, tensor_slice(pool, x, t, 1), (uint32_t[]){n, 0});
        tensor_t *labels = tensor_reshape(pool, tensor_slice(pool, y, t, 1), (uint32_t[]){n, 0});
        h = rnn_step(pool, rnn, chars, h);

        // Fewer names are left at later positions, so those count for less
        uint32_t left = 0;
        for (uint32_t i = 0; i < n; i++)
        {
            left += next[t * n + i] != TENSOR_IGNORE;
        }
        tensor_t *share = tensor_scalar(pool, (float)left / *nchars);
        tensor_t *mean = tensor_cross_entropy(pool, rnn_logits(pool, rnn, h), labels);
        loss = tensor_add(pool, loss, tensor_mul(pool, mean, share));
    }
    return loss;
}

// Return the mean loss over all the characters in a list, or NAN if the pool is
// full. It's done in batches, so the list can be any length.
static float rnn_test(tensor_pool_t *pool, const rnn_t *rnn, const names_t *list)
{
    double total = 0;
    uint32_t seen = 0, nchars;
    for (uint32_t i = 0; i < list->count; i += BATCH)
    {
        tensor_pool_zero(pool);
        uint32_t n = list->count - i < BATCH ? list->count - i : BATCH;
        tensor_t *loss = rnn_loss(pool, rnn, list, i, n, &nchars);
        if (loss == NULL)
        {
            return NAN;
        }
        total += (double)tensor_item(loss) * nchars;
        seen += nchars;
    }
    return (float)(total / seen);
}

// Make up a name. One which gets too long is cut off.
static bool generate(tensor_pool_t *pool, const rnn_t *rnn, tensor_math_rand_generator_t *rng, float temperature, char name[NAMES_MAX + 1])
{
    tensor_pool_zero(pool);
    tensor_t *h = tensor_mat(pool, 1, HIDDEN, NULL);
    int32_t number = NAMES_EDGE;
    int len = 0;
    while (len < NAMES_MAX)
    {
        h = rnn_step(pool, rnn, tensor_create_int32(pool, (uint32_t[]){1, 0}, &number), h);
        tensor_t *next = tensor_sample(pool, rng, rnn_logits(pool, rnn, h), temperature);
        if (next == NULL)
        {
            return false;
        }
        number = tensor_data_int32(next)[0];
        if (number == NAMES_EDGE)
        {
            break;
        }
        name[len++] = names_letter(number);
    }
    name[len] = 0;
    return true;
}

// How much does each memory along the way affect the last prediction? Read
// names of one length, take the loss for the last character only, and measure
// the gradient which reaches the memory after each character.
static bool trace(tensor_pool_t *pool, rnn_t *rnn, const names_t *list, float sizes[TRACE + 1])
{
    tensor_pool_zero(pool);
    tensor_t *x, *y, *h[TRACE + 1];
    if (!names_batch(pool, list, 0, list->count, &x, &y))
    {
        return false;
    }
    uint32_t n = list->count;
    tensor_t *state = tensor_mat(pool, n, HIDDEN, NULL);
    for (uint32_t t = 0; t <= TRACE; t++)
    {
        state = h[t] = rnn_step(pool, rnn, tensor_reshape(pool, tensor_slice(pool, x, t, 1), (uint32_t[]){n, 0}), state);
    }
    tensor_t *labels = tensor_reshape(pool, tensor_slice(pool, y, TRACE, 1), (uint32_t[]){n, 0});
    if (!tensor_backward(tensor_cross_entropy(pool, rnn_logits(pool, rnn, state), labels)))
    {
        return false;
    }
    for (uint32_t t = 0; t <= TRACE; t++)
    {
        const float *g = tensor_grad(h[t]);
        double sum = 0;
        for (uint32_t i = 0; i < tensor_nelems(h[t]); i++)
        {
            sum += (double)g[i] * g[i];
        }
        sizes[t] = (float)sqrt(sum);
    }
    // This was only to look, so don't leave anything for the optimiser
    for (int i = 0; i < PARAMS; i++)
    {
        tensor_zero_grad(rnn->params[i]);
    }
    return true;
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
    rnn_t rnn;
    if (!rnn_create(&rnn, params, rng))
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    uint32_t nparams = 0;
    for (int i = 0; i < PARAMS; i++)
    {
        nparams += tensor_nelems(rnn.params[i]);
    }
    printf("%u training names, %u test names, %u parameters\n\n", train.count, test.count, nparams);

    // Test names of one length, for looking at gradients. There may be none.
    char traced[TRACE_MAX][NAMES_MAX + 1];
    names_t same = {.names = traced};
    for (uint32_t i = 0; i < test.count && same.count < TRACE_MAX; i++)
    {
        if (strlen(test.names[i]) == TRACE)
        {
            strcpy(same.names[same.count++], test.names[i]);
        }
    }
    float before[TRACE + 1], after[TRACE + 1];
    if (same.count > 0 && !trace(step, &rnn, &same, before))
    {
        fprintf(stderr, "can't look at the gradients\n");
        return EXIT_FAILURE;
    }

    float baseline = names_baseline(&train, &test), test_loss = 0;
    for (int epoch = 1; epoch <= EPOCHS; epoch++)
    {
        names_shuffle(&train, rng);
        double total = 0;
        uint32_t seen = 0, nchars;
        for (uint32_t i = 0; i < train.count; i += BATCH)
        {
            tensor_pool_zero(step);
            uint32_t n = train.count - i < BATCH ? train.count - i : BATCH;
            tensor_t *loss = rnn_loss(step, &rnn, &train, i, n, &nchars);
            if (!tensor_backward(loss) || !tensor_adam(rnn.params, PARAMS, LEARNING_RATE))
            {
                fprintf(stderr, "training failed\n");
                return EXIT_FAILURE;
            }
            total += (double)tensor_item(loss) * nchars;
            seen += nchars;
        }

        test_loss = rnn_test(step, &rnn, &test);
        if (isnan(test_loss))
        {
            fprintf(stderr, "testing failed\n");
            return EXIT_FAILURE;
        }
        printf("epoch %2d  train loss %.3f  test loss %.3f\n", epoch, total / seen, test_loss);
        fflush(stdout);
    }

    const float temperatures[] = {0.5f, 1.0f, 1.5f};
    for (int t = 0; t < 3; t++)
    {
        char name[NAMES_MAX + 1];
        printf("\nTemperature %.1f:\n ", temperatures[t]);
        uint32_t real = 0;
        for (int i = 0; i < GENERATE; i++)
        {
            if (!generate(step, &rnn, rng, temperatures[t], name))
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
        printf("\n  %.0f%% of %d are in the list of real names\n", 100.0f * real / GENERATE, GENERATE);
    }

    if (same.count > 0)
    {
        if (!trace(step, &rnn, &same, after))
        {
            fprintf(stderr, "can't look at the gradients\n");
            return EXIT_FAILURE;
        }
        printf("\nGradient reaching the memory, from the last prediction in %u names of %d letters:\n", same.count, TRACE);
        printf("  %-14s  %8s  %8s\n", "", "untrained", "trained");
        for (int t = TRACE; t >= 0; t--)
        {
            printf("  %d %-12s  %8.1f%%  %7.1f%%\n", TRACE - t, TRACE - t == 1 ? "step back" : "steps back", 100 * before[t] / before[TRACE], 100 * after[t] / after[TRACE]);
        }
    }

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);

    // Fail if the network learned badly
    return test_loss < baseline - 0.5f ? EXIT_SUCCESS : EXIT_FAILURE;
}
