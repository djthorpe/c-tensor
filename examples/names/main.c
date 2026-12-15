// Make up new names, one character at a time.
//
// The network sees the last three characters and predicts the next one. It
// learns from 7200 real names. To make up a name, start with nothing, pick a
// character using the network's predictions, add it to the end and repeat,
// until it picks the end of the name.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "names.h"

#define WINDOW 3     // Characters the network can see
#define EMBEDDING 16 // Numbers for each character
#define HIDDEN 128
#define EPOCHS 15
#define BATCH 64
#define LEARNING_RATE 0.001f

#define SHOW 8       // Names to print at each temperature
#define GENERATE 1000

// Every position in every name: the characters before it, and the one there
typedef struct
{
    tensor_t *x; // int32 [count, WINDOW]
    tensor_t *y; // int32 [count]
    uint32_t count;
} examples_t;

// Move everything along one, and put the next character at the end
static void push(int32_t window[WINDOW], int32_t next)
{
    memmove(window, window + 1, (WINDOW - 1) * sizeof(int32_t));
    window[WINDOW - 1] = next;
}

// "ann" gives four examples, with . for the start or end of the name:
//   ... -> a    ..a -> n    .an -> n    ann -> .
static bool make_examples(tensor_pool_t *pool, const names_t *list, examples_t *set)
{
    set->count = 0;
    for (uint32_t i = 0; i < list->count; i++)
    {
        set->count += (uint32_t)strlen(list->names[i]) + 1;
    }
    set->x = tensor_create_int32(pool, (uint32_t[]){set->count, WINDOW, 0}, NULL);
    set->y = tensor_create_int32(pool, (uint32_t[]){set->count, 0}, NULL);
    if (set->x == NULL || set->y == NULL)
    {
        return false;
    }
    int32_t *x = tensor_data_int32(set->x), *y = tensor_data_int32(set->y);
    for (uint32_t i = 0; i < list->count; i++)
    {
        int32_t window[WINDOW] = {NAMES_EDGE};
        size_t len = strlen(list->names[i]);
        for (size_t j = 0; j <= len; j++)
        {
            int32_t next = j < len ? names_number(list->names[i][j]) : NAMES_EDGE;
            memcpy(x, window, sizeof(window));
            x += WINDOW;
            *y++ = next;
            push(window, next);
        }
    }
    return true;
}

static void shuffle(examples_t *set, tensor_math_rand_generator_t *rng)
{
    int32_t *x = tensor_data_int32(set->x), *y = tensor_data_int32(set->y);
    for (uint32_t i = set->count - 1; i > 0; i--)
    {
        uint32_t j = (uint32_t)(tensor_math_rand_uint64(rng) % (i + 1));
        int32_t window[WINDOW], next = y[i];
        memcpy(window, x + (size_t)i * WINDOW, sizeof(window));
        memmove(x + (size_t)i * WINDOW, x + (size_t)j * WINDOW, sizeof(window));
        memcpy(x + (size_t)j * WINDOW, window, sizeof(window));
        y[i] = y[j];
        y[j] = next;
    }
}

// Make up a name. One which gets too long is cut off.
static bool generate(tensor_pool_t *pool, nn_t *net, tensor_math_rand_generator_t *rng, float temperature, char name[NAMES_MAX + 1])
{
    int32_t window[WINDOW] = {NAMES_EDGE};
    int len = 0;
    while (len < NAMES_MAX)
    {
        tensor_pool_zero(pool);
        tensor_t *x = tensor_create_int32(pool, (uint32_t[]){1, WINDOW, 0}, window);
        tensor_t *next = tensor_sample(pool, rng, nn_forward(pool, net, x), temperature);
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
        push(window, number);
    }
    name[len] = 0;
    return true;
}

// The letter whose row of the embedding points in the most similar direction
static char nearest(tensor_t *embedding, int32_t number)
{
    const float *rows = tensor_data(embedding), *a = rows + number * EMBEDDING;
    float best = -2;
    int32_t found = 0;
    for (int32_t i = 1; i < NAMES_CHARS; i++)
    {
        const float *b = rows + i * EMBEDDING;
        float ab = 0, aa = 0, bb = 0;
        for (int j = 0; j < EMBEDDING; j++)
        {
            ab += a[j] * b[j];
            aa += a[j] * a[j];
            bb += b[j] * b[j];
        }
        float similarity = ab / sqrtf(aa * bb);
        if (i != number && similarity > best)
        {
            best = similarity;
            found = i;
        }
    }
    return names_letter(found);
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "usage: %s <file of names>\n", argv[0]);
        return EXIT_FAILURE;
    }

    tensor_pool_t *params = tensor_pool_create(8 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create(32 * 1024 * 1024);
    if (params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);

    names_t train, test;
    examples_t train_set, test_set;
    if (!names_load(params, argv[1], &train, &test) ||
        !make_examples(params, &train, &train_set) || !make_examples(params, &test, &test_set))
    {
        fprintf(stderr, "can't load the names\n");
        return EXIT_FAILURE;
    }
    if (train_set.count < BATCH)
    {
        fprintf(stderr, "need at least %d characters to train with, but there are %u\n", BATCH, train_set.count);
        return EXIT_FAILURE;
    }
    printf("%u training names (%u characters to predict), %u test names\n\n", train.count, train_set.count, test.count);

    nn_t *net = nn_create(params, rng);
    nn_embedding(net, NAMES_CHARS, EMBEDDING, WINDOW);
    nn_linear(net, WINDOW * EMBEDDING, HIDDEN);
    nn_tanh(net);
    nn_linear(net, HIDDEN, NAMES_CHARS);
    printf("Network:\n");
    nn_print(net);

    // What to beat
    float baseline = names_baseline(&train, &test), test_loss = 0;
    printf("\nTest loss, guessing with no idea:              %.3f\n", logf(NAMES_CHARS));
    printf("Test loss, guessing by how common letters are: %.3f\n\n", baseline);

    for (int epoch = 1; epoch <= EPOCHS; epoch++)
    {
        shuffle(&train_set, rng);
        float total = 0;
        uint32_t steps = train_set.count / BATCH;
        for (uint32_t i = 0; i < steps; i++)
        {
            tensor_pool_zero(step);
            tensor_t *logits = nn_forward_train(step, net, tensor_slice(step, train_set.x, i * BATCH, BATCH));
            tensor_t *loss = tensor_cross_entropy(step, logits, tensor_slice(step, train_set.y, i * BATCH, BATCH));
            if (!tensor_backward(loss) || !nn_adam(net, LEARNING_RATE))
            {
                fprintf(stderr, "training failed\n");
                return EXIT_FAILURE;
            }
            total += tensor_item(loss);
        }

        tensor_pool_zero(step);
        tensor_t *loss = tensor_cross_entropy(step, nn_forward(step, net, test_set.x), test_set.y);
        if (loss == NULL)
        {
            fprintf(stderr, "testing failed\n");
            return EXIT_FAILURE;
        }
        test_loss = tensor_item(loss);
        if (epoch == 1 || epoch % 5 == 0)
        {
            printf("epoch %2d  train loss %.3f  test loss %.3f\n", epoch, total / steps, test_loss);
        }
    }

    printf("\nMost similar letter to each, by embedding:\n ");
    for (int32_t i = 1; i < NAMES_CHARS; i++)
    {
        printf(" %c:%c%s", names_letter(i), nearest(nn_weight(net, 0), i), i == 13 ? "\n " : "");
    }
    printf("\n");

    const float temperatures[] = {0.5f, 1.0f, 1.5f};
    for (int t = 0; t < 3; t++)
    {
        char name[NAMES_MAX + 1];
        printf("\nTemperature %.1f:\n ", temperatures[t]);
        uint32_t real = 0;
        for (int i = 0; i < GENERATE; i++)
        {
            if (!generate(step, net, rng, temperatures[t], name))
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

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);

    // Fail if the network learned badly
    return test_loss < baseline - 0.5f ? EXIT_SUCCESS : EXIT_FAILURE;
}
