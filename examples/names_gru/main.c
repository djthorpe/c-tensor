// Make up new names with a gated recurrent unit (GRU), and compare it with the
// simpler recurrent network (RNN) from examples/names_rnn.
//
// Both are built from layers, and trained and tested by the same code. The
// only difference is the layer with the memory: nn_rnn or nn_gru.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "../names/names.h"

#define EMBEDDING 16   // Numbers for each character
#define HIDDEN_RNN 128 // Numbers in the memory of the RNN
#define HIDDEN_GRU 72  // Fewer, so both have about as many parameters
#define EPOCHS 10
#define BATCH 32       // Names
#define LEARNING_RATE 0.002f

#define SHOW 8         // Names to print at each temperature
#define GENERATE 1000
#define TRACE 8        // Length of the names used to look at gradients
#define TRACE_MAX 100  // Names to use, at most

#define MEMORY 1       // The layer with the memory, counting from zero

typedef struct
{
    nn_t *net;
    tensor_math_rand_generator_t *rng;
    names_t train, test;
    float loss;              // On the test names
    float before[TRACE + 1]; // Gradient at each step, before training
    float after[TRACE + 1];  // and after
} model_t;

// The characters at one position, as a column: one row for each name
static tensor_t *position(tensor_pool_t *pool, tensor_t *x, uint32_t t)
{
    return tensor_reshape(pool, tensor_slice(pool, x, t, 1), (uint32_t[]){tensor_dim(x, 1), 1, 0});
}

// The same for the labels, which have only one dimension
static tensor_t *labels(tensor_pool_t *pool, tensor_t *y, uint32_t t)
{
    return tensor_reshape(pool, tensor_slice(pool, y, t, 1), (uint32_t[]){tensor_dim(y, 1), 0});
}

// How many labels aren't padding
static uint32_t count(tensor_t *y)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < tensor_nelems(y); i++)
    {
        n += tensor_data_int32(y)[i] != TENSOR_IGNORE;
    }
    return n;
}

// Read n names, and return the mean loss over all their characters. Sets
// nchars to how many there were.
static tensor_t *names_loss(tensor_pool_t *pool, nn_t *net, const names_t *list, uint32_t start, uint32_t n, bool train, uint32_t *nchars)
{
    tensor_t *x, *y;
    if (!names_batch(pool, list, start, n, &x, &y))
    {
        return NULL;
    }
    *nchars = count(y);

    nn_state_t state = {0}; // The memory starts empty
    tensor_t *loss = tensor_scalar(pool, 0);
    for (uint32_t t = 0; loss != NULL && t < tensor_dim(x, 0); t++)
    {
        tensor_t *letters = position(pool, x, t);
        tensor_t *logits = train ? nn_forward_step_train(pool, net, letters, &state) : nn_forward_step(pool, net, letters, &state);
        tensor_t *next = labels(pool, y, t);
        if (logits == NULL || next == NULL)
        {
            return NULL;
        }

        // Fewer names are left at later positions, so those count for less
        tensor_t *share = tensor_scalar(pool, (float)count(next) / *nchars);
        loss = tensor_add(pool, loss, tensor_mul(pool, tensor_cross_entropy(pool, logits, next), share));
    }
    return loss;
}

// Go through a list in batches, and return the mean loss over all its
// characters, or NAN on error. Trains the network if train is true.
static float epoch(tensor_pool_t *pool, model_t *model, const names_t *list, bool train)
{
    double total = 0;
    uint32_t seen = 0, nchars;
    for (uint32_t i = 0; i < list->count; i += BATCH)
    {
        tensor_pool_zero(pool);
        uint32_t n = list->count - i < BATCH ? list->count - i : BATCH;
        tensor_t *loss = names_loss(pool, model->net, list, i, n, train, &nchars);
        if (loss == NULL || (train && (!tensor_backward(loss) || !nn_adam(model->net, LEARNING_RATE))))
        {
            return NAN;
        }
        total += (double)tensor_item(loss) * nchars;
        seen += nchars;
    }
    return (float)(total / seen);
}

// Make up a name. One which gets too long is cut off.
static bool generate(tensor_pool_t *pool, model_t *model, float temperature, char name[NAMES_MAX + 1])
{
    tensor_pool_zero(pool);
    nn_state_t state = {0};
    int32_t number = NAMES_EDGE;
    int len = 0;
    while (len < NAMES_MAX)
    {
        tensor_t *x = tensor_create_int32(pool, (uint32_t[]){1, 1, 0}, &number);
        tensor_t *next = tensor_sample(pool, model->rng, nn_forward_step(pool, model->net, x, &state), temperature);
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

// Measure the gradient which reaches the memory at each step, from the loss
// for the last character only, in names of one length. See names_rnn.
static bool trace(tensor_pool_t *pool, model_t *model, float sizes[TRACE + 1])
{
    char names[TRACE_MAX][NAMES_MAX + 1];
    names_t list = {.names = names};
    for (uint32_t i = 0; i < model->test.count && list.count < TRACE_MAX; i++)
    {
        if (strlen(model->test.names[i]) == TRACE)
        {
            strcpy(names[list.count++], model->test.names[i]);
        }
    }
    if (list.count == 0)
    {
        return false;
    }

    tensor_pool_zero(pool);
    tensor_t *x, *y, *h[TRACE + 1], *logits = NULL;
    if (!names_batch(pool, &list, 0, list.count, &x, &y))
    {
        return false;
    }
    nn_state_t state = {0};
    for (uint32_t t = 0; t <= TRACE; t++)
    {
        logits = nn_forward_step_train(pool, model->net, position(pool, x, t), &state);
        h[t] = state.h[MEMORY];
    }
    if (!tensor_backward(tensor_cross_entropy(pool, logits, labels(pool, y, TRACE))))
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
    nn_zero_grad(model->net); // This was only to look
    return true;
}

// Build a network. Each has its own random numbers and its own copy of the
// names, so they don't affect each other.
static bool create(tensor_pool_t *pool, model_t *model, const char *path, void (*memory)(nn_t *, uint32_t, uint32_t), uint32_t hidden)
{
    model->rng = tensor_math_rand_generator_create(pool, 1);
    model->net = nn_create(pool, model->rng);
    nn_embedding(model->net, NAMES_CHARS, EMBEDDING, 1);
    memory(model->net, EMBEDDING, hidden);
    nn_linear(model->net, hidden, NAMES_CHARS);
    nn_print(model->net);
    printf("\n");
    return names_load(pool, path, &model->train, &model->test);
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "usage: %s <file of names>\n", argv[0]);
        return EXIT_FAILURE;
    }
    tensor_pool_t *params = tensor_pool_create(16 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create(128 * 1024 * 1024);
    if (params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    model_t rnn = {0}, gru = {0};
    if (!create(params, &rnn, argv[1], nn_rnn, HIDDEN_RNN) ||
        !create(params, &gru, argv[1], nn_gru, HIDDEN_GRU))
    {
        return EXIT_FAILURE;
    }
    model_t *models[] = {&rnn, &gru};

    // There may be no names of the right length to look at
    bool traced = trace(step, &rnn, rnn.before) && trace(step, &gru, gru.before);

    printf("Test loss         RNN     GRU\n");
    for (int e = 1; e <= EPOCHS; e++)
    {
        for (int m = 0; m < 2; m++)
        {
            names_shuffle(&models[m]->train, models[m]->rng);
            float loss = epoch(step, models[m], &models[m]->train, true);
            models[m]->loss = epoch(step, models[m], &models[m]->test, false);
            if (isnan(loss) || isnan(models[m]->loss))
            {
                fprintf(stderr, "training failed\n");
                return EXIT_FAILURE;
            }
        }
        printf("epoch %2d        %.3f   %.3f\n", e, rnn.loss, gru.loss);
        fflush(stdout);
    }

    const float temperatures[] = {0.5f, 1.0f, 1.5f};
    for (int t = 0; t < 3; t++)
    {
        printf("\nTemperature %.1f, from the GRU:\n ", temperatures[t]);
        uint32_t real = 0;
        for (int i = 0; i < GENERATE; i++)
        {
            char name[NAMES_MAX + 1];
            if (!generate(step, &gru, temperatures[t], name))
            {
                fprintf(stderr, "generating failed\n");
                return EXIT_FAILURE;
            }
            if (i < SHOW)
            {
                printf(" %s", name);
            }
            real += names_contain(&gru.train, name) || names_contain(&gru.test, name);
        }
        printf("\n  %.0f%% of %d are in the list of real names\n", 100.0f * real / GENERATE, GENERATE);
    }

    if (traced && trace(step, &rnn, rnn.after) && trace(step, &gru, gru.after))
    {
        printf("\nGradient reaching the memory, from the last prediction in names of %d letters:\n", TRACE);
        printf("                     untrained          trained\n");
        printf("                    RNN     GRU      RNN     GRU\n");
        for (int t = TRACE; t >= 0; t--)
        {
            printf("  %d %-10s  %6.1f%% %6.1f%%  %6.1f%% %6.1f%%\n", TRACE - t, TRACE - t == 1 ? "step back" : "steps back",
                   100 * rnn.before[t] / rnn.before[TRACE], 100 * gru.before[t] / gru.before[TRACE],
                   100 * rnn.after[t] / rnn.after[TRACE], 100 * gru.after[t] / gru.after[TRACE]);
        }
    }

    // Fail if the network learned badly
    float baseline = names_baseline(&gru.train, &gru.test);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return gru.loss < baseline - 0.5f ? EXIT_SUCCESS : EXIT_FAILURE;
}
