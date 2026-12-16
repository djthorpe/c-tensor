// Make up new names with attention: a tiny transformer, the kind of network
// behind GPT.
//
// The networks in examples/names_rnn and names_gru squeeze everything they've
// read into a memory. This one keeps every character, and at each position
// looks back at whichever ones matter. The network is written out by hand.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/tensor.h>
#include "../names/names.h"

#define WIDTH 28     // Numbers for each character, all the way through
#define HEADS 2      // Each looks for something different
#define LAYERS 2
#define EPOCHS 20
#define BATCH 32     // Names
#define LEARNING_RATE 0.006f // At the start. It falls to zero by the end

#define LENGTH (NAMES_MAX + 1) // Most positions: the start, then every letter
#define SHOW 8                 // Names to print at each temperature
#define GENERATE 1000
#define TRACE 8                // Length of the names used to look at gradients
#define TRACE_MAX 100          // Names to use, at most

// Two steps: look at the other characters, then think about what was found
typedef struct
{
    tensor_t *scale1, *shift1;     // [WIDTH]
    tensor_t *wq, *wk, *wv, *wo;   // [WIDTH, WIDTH]
    tensor_t *scale2, *shift2;     // [WIDTH]
    tensor_t *w1, *b1;             // [WIDTH, 4 * WIDTH] and [4 * WIDTH]
    tensor_t *w2, *b2;             // [4 * WIDTH, WIDTH] and [WIDTH]
} block_t;

#define MAX_PARAMS (6 + 12 * LAYERS)

typedef struct
{
    tensor_t *characters; // [NAMES_CHARS, WIDTH]
    tensor_t *positions;  // [LENGTH, WIDTH]
    block_t blocks[LAYERS];
    tensor_t *scale, *shift; // [WIDTH]
    tensor_t *wy, *by;       // [WIDTH, NAMES_CHARS] and [NAMES_CHARS], to the logits

    tensor_t *params[MAX_PARAMS]; // All of the above, for the optimiser
    size_t nparams;
} model_t;

// What happened inside, to look at afterwards
typedef struct
{
    tensor_t *x;               // What goes into the first block: [n, length, WIDTH]
    tensor_t *weights[LAYERS]; // [n, HEADS, length, length]
} inside_t;

///////////////////////////////////////////////////////////////////////////////
// WEIGHTS

static tensor_t *param(model_t *model, tensor_t *t)
{
    model->params[model->nparams++] = t;
    return t;
}

static tensor_t *weights(model_t *model, tensor_pool_t *pool, tensor_math_rand_generator_t *rng, uint32_t in, uint32_t out, float stddev)
{
    return param(model, tensor_param(pool, tensor_randn(pool, rng, (uint32_t[]){in, out, 0}, stddev)));
}

// Every element starts with the same value
static tensor_t *constant(model_t *model, tensor_pool_t *pool, uint32_t n, float value)
{
    tensor_t *t = tensor_param(pool, tensor_vec(pool, n, NULL));
    for (uint32_t i = 0; t != NULL && i < n; i++)
    {
        tensor_data(t)[i] = value;
    }
    return param(model, t);
}

// Returns false if the pool is full
static bool model_create(model_t *model, tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    const float stddev = 1 / sqrtf(WIDTH), small = 0.2f;
    memset(model, 0, sizeof(*model));
    model->characters = weights(model, pool, rng, NAMES_CHARS, WIDTH, small);
    model->positions = weights(model, pool, rng, LENGTH, WIDTH, small);
    for (int i = 0; i < LAYERS; i++)
    {
        block_t *block = &model->blocks[i];
        block->scale1 = constant(model, pool, WIDTH, 1);
        block->shift1 = constant(model, pool, WIDTH, 0);
        block->wq = weights(model, pool, rng, WIDTH, WIDTH, stddev);
        block->wk = weights(model, pool, rng, WIDTH, WIDTH, stddev);
        block->wv = weights(model, pool, rng, WIDTH, WIDTH, stddev);
        block->wo = weights(model, pool, rng, WIDTH, WIDTH, stddev);
        block->scale2 = constant(model, pool, WIDTH, 1);
        block->shift2 = constant(model, pool, WIDTH, 0);
        block->w1 = weights(model, pool, rng, WIDTH, 4 * WIDTH, stddev);
        block->b1 = constant(model, pool, 4 * WIDTH, 0);
        block->w2 = weights(model, pool, rng, 4 * WIDTH, WIDTH, stddev / 2);
        block->b2 = constant(model, pool, WIDTH, 0);
    }
    model->scale = constant(model, pool, WIDTH, 1);
    model->shift = constant(model, pool, WIDTH, 0);
    model->wy = weights(model, pool, rng, WIDTH, NAMES_CHARS, stddev);
    model->by = constant(model, pool, NAMES_CHARS, 0);
    for (size_t i = 0; i < model->nparams; i++)
    {
        if (model->params[i] == NULL)
        {
            return false;
        }
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// THE NETWORK
//
// The shapes are for n names with length positions each.

// Multiply by some weights, and split the result between the heads:
// [n, length, WIDTH] -> [n, HEADS, length, WIDTH / HEADS]
static tensor_t *heads(tensor_pool_t *pool, tensor_t *x, tensor_t *w)
{
    uint32_t dims[] = {tensor_dim(x, 0), tensor_dim(x, 1), HEADS, WIDTH / HEADS, 0};
    return tensor_transpose(pool, tensor_reshape(pool, tensor_matmul(pool, x, w), dims), 1, 2);
}

// Let each position look at itself and the ones before it. Returns a mixture
// of what it found: [n, length, WIDTH]
static tensor_t *attention(tensor_pool_t *pool, const block_t *block, tensor_t *x, tensor_t **looked)
{
    uint32_t n = tensor_dim(x, 0), length = tensor_dim(x, 1);
    tensor_t *q = heads(pool, x, block->wq); // What is each position looking for?
    tensor_t *k = heads(pool, x, block->wk); // What does each one have?
    tensor_t *v = heads(pool, x, block->wv); // What does it say, if it's looked at?

    // How well does each position's query match each position's key? Divided
    // so that the size of the scores doesn't depend on how many numbers are
    // added up for each. [n, HEADS, length, length]
    tensor_t *scores = tensor_matmul(pool, q, tensor_transpose(pool, k, 2, 3));
    scores = tensor_mul(pool, scores, tensor_scalar(pool, 1 / sqrtf(WIDTH / HEADS)));

    // No looking ahead, or it would see the answers
    tensor_t *mask = tensor_mat(pool, length, length, NULL);
    for (uint32_t i = 0; mask != NULL && i < length; i++)
    {
        for (uint32_t j = i + 1; j < length; j++)
        {
            tensor_data(mask)[i * length + j] = -INFINITY;
        }
    }

    // Turn the scores into shares which add up to 1, and mix the values
    tensor_t *shares = *looked = tensor_softmax(pool, tensor_add(pool, scores, mask));
    tensor_t *mixed = tensor_transpose(pool, tensor_matmul(pool, shares, v), 1, 2);
    return tensor_matmul(pool, tensor_reshape(pool, mixed, (uint32_t[]){n, length, WIDTH, 0}), block->wo);
}

// Each position by itself: two layers, as in examples/mnist
static tensor_t *think(tensor_pool_t *pool, const block_t *block, tensor_t *x)
{
    tensor_t *h = tensor_relu(pool, tensor_add(pool, tensor_matmul(pool, x, block->w1), block->b1));
    return tensor_add(pool, tensor_matmul(pool, h, block->w2), block->b2);
}

static tensor_t *normalise(tensor_pool_t *pool, tensor_t *x, tensor_t *scale, tensor_t *shift)
{
    return tensor_add(pool, tensor_mul(pool, tensor_layernorm(pool, x), scale), shift);
}

// Read names, as int32 [length, n], and return the logits for the character
// after every position: [length, n, NAMES_CHARS]
static tensor_t *model_logits(tensor_pool_t *pool, const model_t *model, tensor_t *chars, inside_t *inside)
{
    if (chars == NULL)
    {
        return NULL;
    }

    // Each character's row, plus a row for where it is. From here on the names
    // come first: [n, length, WIDTH]
    tensor_t *x = tensor_transpose(pool, tensor_gather(pool, model->characters, chars), 0, 1);
    x = inside->x = tensor_add(pool, x, tensor_slice(pool, model->positions, 0, tensor_dim(chars, 0)));
    for (int i = 0; x != NULL && i < LAYERS; i++)
    {
        // Add to x, rather than replace it
        const block_t *block = &model->blocks[i];
        tensor_t *normal = normalise(pool, x, block->scale1, block->shift1);
        if (normal == NULL)
        {
            return NULL;
        }
        x = tensor_add(pool, x, attention(pool, block, normal, &inside->weights[i]));
        x = tensor_add(pool, x, think(pool, block, normalise(pool, x, block->scale2, block->shift2)));
    }
    x = normalise(pool, x, model->scale, model->shift);
    return tensor_transpose(pool, tensor_add(pool, tensor_matmul(pool, x, model->wy), model->by), 0, 1);
}

// Read n names, all at once, and return the mean loss over all their
// characters. Sets nchars to how many there were.
static tensor_t *model_loss(tensor_pool_t *pool, const model_t *model, const names_t *list, uint32_t start, uint32_t n, uint32_t *nchars)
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
    inside_t inside;
    tensor_t *logits = model_logits(pool, model, x, &inside);
    return tensor_cross_entropy(pool, tensor_reshape(pool, logits, (uint32_t[]){total, NAMES_CHARS, 0}),
                                tensor_reshape(pool, y, (uint32_t[]){total, 0}));
}

// Go through a list in batches, and return the mean loss over all its
// characters, or NAN on error. Trains the network, unless the learning rates
// are zero: it goes from lr at the start to next at the end.
static float epoch(tensor_pool_t *pool, model_t *model, const names_t *list, float lr, float next)
{
    double total = 0;
    uint32_t seen = 0, nchars;
    for (uint32_t i = 0; i < list->count; i += BATCH)
    {
        tensor_pool_zero(pool);
        uint32_t n = list->count - i < BATCH ? list->count - i : BATCH;
        tensor_t *loss = model_loss(pool, model, list, i, n, &nchars);
        float rate = lr + (next - lr) * i / list->count;
        if (loss == NULL || (lr > 0 && (!tensor_backward(loss) || !tensor_adam(model->params, model->nparams, rate))))
        {
            return NAN;
        }
        total += (double)tensor_item(loss) * nchars;
        seen += nchars;
    }
    return (float)(total / seen);
}

///////////////////////////////////////////////////////////////////////////////
// USING IT

// Make up a name. One which gets too long is cut off. There's no memory, so
// it reads the whole name again for every new character.
static bool generate(tensor_pool_t *pool, const model_t *model, tensor_math_rand_generator_t *rng, float temperature, char name[NAMES_MAX + 1])
{
    tensor_pool_zero(pool);
    int32_t chars[LENGTH] = {NAMES_EDGE};
    uint32_t len = 0;
    while (len < NAMES_MAX)
    {
        inside_t inside;
        tensor_t *logits = model_logits(pool, model, tensor_create_int32(pool, (uint32_t[]){len + 1, 1, 0}, chars), &inside);

        // Only the last position's prediction is new
        tensor_t *last = logits ? tensor_reshape(pool, tensor_slice(pool, logits, len, 1), (uint32_t[]){1, NAMES_CHARS, 0}) : NULL;
        tensor_t *next = tensor_sample(pool, rng, last, temperature);
        if (next == NULL)
        {
            return false;
        }
        int32_t number = tensor_data_int32(next)[0];
        if (number == NAMES_EDGE)
        {
            break;
        }
        name[len++] = names_letter(number);
        chars[len] = number;
    }
    name[len] = 0;
    return true;
}

// Print how much each head in the last layer looks at each character
static bool show(tensor_pool_t *pool, const model_t *model, const char *name)
{
    tensor_pool_zero(pool);
    char copy[1][NAMES_MAX + 1];
    strcpy(copy[0], name);
    names_t list = {.names = copy, .count = 1};
    tensor_t *x, *y;
    inside_t inside;
    if (!names_batch(pool, &list, 0, 1, &x, &y) || model_logits(pool, model, x, &inside) == NULL)
    {
        return false;
    }
    uint32_t length = tensor_dim(x, 0);
    const float *shares = tensor_data(inside.weights[LAYERS - 1]);
    printf("\nWhere it looks in \"%s\", after reading each letter on the left:\n", name);
    for (uint32_t h = 0; h < HEADS; h++)
    {
        printf("\n  head %u", h + 1);
        for (uint32_t j = 0; j < length; j++)
        {
            printf("    %c", j == 0 ? '.' : name[j - 1]);
        }
        printf("\n");
        for (uint32_t i = 0; i < length; i++)
        {
            printf("       %c", i == 0 ? '.' : name[i - 1]);
            for (uint32_t j = 0; j <= i; j++)
            {
                printf(" %3.0f%%", 100 * shares[(h * length + i) * length + j]);
            }
            printf("\n");
        }
    }
    return true;
}

// Measure the gradient which reaches each position, from the loss for the last
// character only, in names of one length. See names_rnn.
static bool trace(tensor_pool_t *pool, model_t *model, const names_t *list, float sizes[TRACE + 1])
{
    tensor_pool_zero(pool);
    tensor_t *x, *y;
    inside_t inside;
    if (!names_batch(pool, list, 0, list->count, &x, &y))
    {
        return false;
    }
    uint32_t n = list->count;
    tensor_t *logits = model_logits(pool, model, x, &inside);
    if (logits == NULL || !tensor_backward(tensor_cross_entropy(pool,
            tensor_reshape(pool, tensor_slice(pool, logits, TRACE, 1), (uint32_t[]){n, NAMES_CHARS, 0}),
            tensor_reshape(pool, tensor_slice(pool, y, TRACE, 1), (uint32_t[]){n, 0}))))
    {
        return false;
    }
    const float *g = tensor_grad(inside.x);
    for (uint32_t t = 0; t <= TRACE; t++)
    {
        double sum = 0;
        for (uint32_t i = 0; i < n; i++)
        {
            for (uint32_t j = 0; j < WIDTH; j++)
            {
                float value = g[(i * (TRACE + 1) + t) * WIDTH + j];
                sum += (double)value * value;
            }
        }
        sizes[t] = (float)sqrt(sum);
    }
    for (size_t i = 0; i < model->nparams; i++)
    {
        tensor_zero_grad(model->params[i]); // This was only to look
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
    model_t model;
    if (!model_create(&model, params, rng))
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    uint32_t total = 0;
    for (size_t i = 0; i < model.nparams; i++)
    {
        total += tensor_nelems(model.params[i]);
    }
    printf("%d layers of %d heads, %d wide, %u parameters\n\n", LAYERS, HEADS, WIDTH, total);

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
    if (same.count > 0 && !trace(step, &model, &same, before))
    {
        fprintf(stderr, "can't look at the gradients\n");
        return EXIT_FAILURE;
    }

    float test_loss = 0;
    for (int e = 1; e <= EPOCHS; e++)
    {
        names_shuffle(&train, rng);
        // Big steps at first, then smaller ones to settle
        float lr = LEARNING_RATE * (EPOCHS - e + 1) / EPOCHS, next = LEARNING_RATE * (EPOCHS - e) / EPOCHS;
        float loss = epoch(step, &model, &train, lr, next);
        test_loss = epoch(step, &model, &test, 0, 0);
        if (isnan(loss) || isnan(test_loss))
        {
            fprintf(stderr, "training failed\n");
            return EXIT_FAILURE;
        }
        printf("epoch %2d  train loss %.3f  test loss %.3f\n", e, loss, test_loss);
        fflush(stdout);
    }

    const float temperatures[] = {0.5f, 1.0f, 1.5f};
    for (int t = 0; t < 3; t++)
    {
        printf("\nTemperature %.1f:\n ", temperatures[t]);
        uint32_t real = 0;
        for (int i = 0; i < GENERATE; i++)
        {
            char name[NAMES_MAX + 1];
            if (!generate(step, &model, rng, temperatures[t], name))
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

    if (!show(step, &model, "christina") || (same.count > 0 && !trace(step, &model, &same, after)))
    {
        fprintf(stderr, "can't look inside\n");
        return EXIT_FAILURE;
    }
    if (same.count > 0)
    {
        printf("\nGradient reaching each position, from the last prediction in %u names of %d letters:\n", same.count, TRACE);
        printf("  %-14s  %8s  %8s\n", "", "untrained", "trained");
        for (int t = TRACE; t >= 0; t--)
        {
            printf("  %d %-12s  %8.1f%%  %7.1f%%\n", TRACE - t, TRACE - t == 1 ? "step back" : "steps back", 100 * before[t] / before[TRACE], 100 * after[t] / after[TRACE]);
        }
    }

    // Fail if the network learned badly
    float baseline = names_baseline(&train, &test);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return test_loss < baseline - 0.5f ? EXIT_SUCCESS : EXIT_FAILURE;
}
