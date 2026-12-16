// Put operations in a list and run them later, so that the results can share
// memory, and the GPU can be sent many operations at once: first for a network small enough to print, then for training a GPT.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>

// The size of the network in books_gpt, and of the batches it's trained with
#define TOKENS 4096
#define WIDTH 256
#define HEADS 4
#define LAYERS 4
#define LENGTH 128
#define BATCH 16
#define STEPS 5

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// Two layers: [4,2] -> [4,3] -> [4,3]
static tensor_t *small_network(tensor_pool_t *pool, tensor_t *x, tensor_t *w1, tensor_t *b, tensor_t *w2)
{
    tensor_t *h = tensor_relu(pool, tensor_add(pool, tensor_matmul(pool, x, w1), b));
    return tensor_matmul(pool, h, w2);
}

// Print the list for a small network, forwards only and then for training
static bool print_lists(tensor_pool_t *pool)
{
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    tensor_t *x = tensor_randn(pool, rng, (uint32_t[]){4, 2, 0}, 1);
    tensor_t *w1 = tensor_param(pool, tensor_randn(pool, rng, (uint32_t[]){2, 3, 0}, 1));
    tensor_t *b = tensor_param(pool, tensor_randn(pool, rng, (uint32_t[]){3, 0}, 1));
    tensor_t *w2 = tensor_param(pool, tensor_randn(pool, rng, (uint32_t[]){3, 3, 0}, 1));

    tensor_pool_lazy(pool, TENSOR_LAZY_REUSE | TENSOR_LAZY_PRINT);
    printf("Forwards only:\n\n");
    bool ok = tensor_run(small_network(pool, x, w1, b, w2));
    printf("\nForwards and backwards:\n\n");
    return ok && tensor_backward(tensor_mean(pool, small_network(pool, x, w1, b, w2)));
}

// Train a GPT for a few steps on made-up text. Returns the time for each step in
// seconds, or zero on error, and sets the memory for a step and the last loss.
// The first step isn't counted, as the memory is new.
static double time_training(tensor_pool_t *step, uint32_t flags, size_t *memory, float *loss)
{
    tensor_pool_t *params = tensor_pool_create(128 * 1024 * 1024);
    tensor_math_rand_generator_t *rng = params ? tensor_math_rand_generator_create(params, 1) : NULL;
    if (rng == NULL)
    {
        tensor_pool_destroy(params);
        return 0;
    }
    nn_t *net = nn_create(params, rng);
    nn_tokens(net, TOKENS, WIDTH, LENGTH);
    for (int i = 0; i < LAYERS; i++)
    {
        nn_dropout(net, 0.1f);
        nn_transformer(net, WIDTH, HEADS);
    }
    nn_dropout(net, 0.1f);
    nn_layernorm(net, WIDTH);
    nn_linear(net, WIDTH, TOKENS);

    tensor_pool_lazy(step, flags);
    double start = 0;
    for (int i = 0; i <= STEPS; i++)
    {
        start = i == 1 ? now() : start;
        tensor_pool_zero(step);
        tensor_t *x = tensor_create_int32(step, (uint32_t[]){BATCH, LENGTH, 0}, NULL);
        tensor_t *y = tensor_create_int32(step, (uint32_t[]){BATCH * LENGTH, 0}, NULL);
        for (int j = 0; x != NULL && y != NULL && j < BATCH * LENGTH; j++)
        {
            // Each token follows from the one before, so there's something to learn
            tensor_data_int32(x)[j] = j * 7 % TOKENS;
            tensor_data_int32(y)[j] = (j + 1) * 7 % TOKENS;
        }
        tensor_t *logits = y ? nn_forward_train(step, net, x) : NULL;
        tensor_t *t = tensor_cross_entropy(step, tensor_reshape(step, logits, (uint32_t[]){BATCH * LENGTH, TOKENS, 0}), y);
        if (!tensor_backward(t) || !nn_adam(net, 0.0001f))
        {
            tensor_pool_destroy(params);
            return 0;
        }
        *loss = tensor_item(t);
        *memory = tensor_pool_used(step);
    }
    tensor_pool_destroy(params);
    return (now() - start) / STEPS;
}

int main(void)
{
    tensor_pool_t *small = tensor_pool_create(64 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)1024 * 1024 * 1024);
    if (small == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    if (!print_lists(small))
    {
        return EXIT_FAILURE;
    }

    bool gpu = tensor_use_gpu(true);
    if (!gpu)
    {
        printf("\nThere's no GPU to use, so this will take about a minute. On a Mac with Apple silicon, add CTENSOR_METAL=ON\n");
    }
    const struct
    {
        const char *name;
        uint32_t flags;
    } ways[] = {
        {"straight away", 0},
        {"from a list", TENSOR_LAZY_LIST},
        {"... and reusing memory", TENSOR_LAZY_REUSE},
        {"... and sent in batches", TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH},
    };
    const size_t nways = gpu ? 4 : 3; // Batches are only for the GPU
    printf("\nOne step of training a GPT:\n\n");
    printf("  operations run           memory      time       loss\n");
    bool same = true, close = true;
    float first = 0;
    for (size_t i = 0; i < nways; i++)
    {
        size_t memory;
        float loss;
        double time = time_training(step, ways[i].flags, &memory, &loss);
        if (time == 0)
        {
            fprintf(stderr, "training failed\n");
            return EXIT_FAILURE;
        }
        printf("  %-23s  %3.0f MB  %5.0f ms  %.7f\n", ways[i].name, memory / (1024.0 * 1024), time * 1e3, loss);
        fflush(stdout);
        first = i == 0 ? loss : first;
        if (ways[i].flags & TENSOR_LAZY_BATCH)
        {
            // More of the work is on the GPU, which rounds differently
            close = fabsf(loss - first) < 0.001f;
        }
        else
        {
            // Not just close: the same sums are done, in the same order
            same = same && loss == first;
        }
    }
    tensor_pool_destroy(step);
    tensor_pool_destroy(small);

    printf("\nThe first three losses are %s\n", same ? "exactly the same" : "DIFFERENT");
    if (gpu)
    {
        printf("The last one is %s\n", close ? "the same, apart from rounding" : "DIFFERENT");
    }
    return same && close ? EXIT_SUCCESS : EXIT_FAILURE;
}
