// Compare the CPU with a Mac's GPU, using Metal: first for multiplying matrices, then for
// training GPTs of different sizes, and then moving one operation at a time to the GPU.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>

#define LETTERS 65 // As many as there might be letters and punctuation marks
#define TOKENS 4096 // As many as in books_gpt

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// How long it takes to multiply two size x size matrices, in seconds, or zero
// on error. Takes the fastest of several.
static double time_matmul(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, uint32_t size, bool gpu)
{
    tensor_use_gpu(gpu);
    double best = 0;
    for (int i = 0; i < 5; i++)
    {
        tensor_pool_zero(pool);
        tensor_t *a = tensor_randn(pool, rng, (uint32_t[]){size, size, 0}, 1);
        tensor_t *b = tensor_randn(pool, rng, (uint32_t[]){size, size, 0}, 1);
        double start = now();
        if (tensor_matmul(pool, a, b) == NULL)
        {
            return 0;
        }
        double time = now() - start;
        best = i == 0 || time < best ? time : best;
    }
    return best;
}

// The size of a GPT, and of the batches to train it with
typedef struct
{
    uint32_t count; // How many different tokens there are
    uint32_t width, heads, layers, batch, length;
} size_config_t;

// Train a GPT for a few steps on made-up text, with some of the operations on the
// GPU: see tensor_use_gpu_for. Returns the time for each step
// in seconds, or zero on error, and sets loss to the last one. The first step
// isn't counted, as the memory is new.
static double time_training(tensor_pool_t *step, const size_config_t *size, uint32_t operations, int steps, uint32_t *nparams, float *loss)
{
    tensor_use_gpu_for(operations);
    tensor_pool_t *params = tensor_pool_create(512 * 1024 * 1024);
    if (params == NULL || !tensor_pool_gpu(params))
    {
        fprintf(stderr, "There isn't enough memory which the GPU can use\n");
        tensor_pool_destroy(params);
        return 0;
    }
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);
    nn_t *net = nn_create(params, rng);
    nn_tokens(net, size->count, size->width, size->length);
    for (uint32_t i = 0; i < size->layers; i++)
    {
        nn_transformer(net, size->width, size->heads);
    }
    nn_layernorm(net, size->width);
    nn_linear(net, size->width, size->count);

    // Each token follows from the one before, so there's something to learn
    uint32_t total = size->batch * size->length;
    tensor_t *x = tensor_create_int32(params, (uint32_t[]){size->batch, size->length, 0}, NULL);
    tensor_t *y = tensor_create_int32(params, (uint32_t[]){total, 0}, NULL);
    double start = 0;
    for (uint32_t i = 0; x != NULL && y != NULL && i < total; i++)
    {
        tensor_data_int32(x)[i] = (int32_t)(i * 7 % size->count);
        tensor_data_int32(y)[i] = (int32_t)((i + 1) * 7 % size->count);
    }
    for (int i = 0; i <= steps; i++)
    {
        start = i == 1 ? now() : start;
        tensor_pool_zero(step);
        tensor_t *logits = nn_forward_train(step, net, x);
        tensor_t *t = tensor_cross_entropy(step, tensor_reshape(step, logits, (uint32_t[]){total, size->count, 0}), y);
        if (t == NULL || !tensor_backward(t) || !nn_adam(net, 0.001f))
        {
            tensor_pool_destroy(params);
            return 0;
        }
        *loss = tensor_item(t);
    }
    double time = (now() - start) / steps;

    // Both tables in nn_tokens, then the blocks, the layernorm and the last layer
    uint32_t w = size->width;
    *nparams = (size->count + size->length) * w + size->layers * (12 * w * w + 9 * w) + 2 * w + (w + 1) * size->count;
    tensor_pool_destroy(params);
    return time;
}

int main(void)
{
    if (!tensor_use_gpu(true))
    {
        fprintf(stderr, "There's no GPU to use. On a Mac with Apple silicon, build with: make CTENSOR_METAL=ON metal\n");
        return EXIT_FAILURE;
    }
    tensor_pool_t *pool = tensor_pool_create((size_t)3 * 1024 * 1024 * 1024);
    tensor_pool_t *random = tensor_pool_create(4096);
    tensor_math_rand_generator_t *rng = random ? tensor_math_rand_generator_create(random, 1) : NULL;
    if (pool == NULL || rng == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    // Otherwise the CPU would do all the work, and we'd be comparing it with itself
    if (!tensor_pool_gpu(pool))
    {
        fprintf(stderr, "The GPU can't use a pool of 3 GB\n");
        return EXIT_FAILURE;
    }

    printf("Multiplying two matrices:\n\n");
    printf("         size        CPU   with GPU\n");
    for (uint32_t size = 64; size <= 2048; size *= 2)
    {
        double cpu = time_matmul(pool, rng, size, false), gpu = time_matmul(pool, rng, size, true);
        if (cpu == 0 || gpu == 0)
        {
            return EXIT_FAILURE;
        }
        printf("  %4u x %-4u  %6.2f ms  %6.2f ms  %5.1f times faster\n", size, size, cpu * 1e3, gpu * 1e3, cpu / gpu);
        fflush(stdout);
    }

    const size_config_t sizes[] = {
        {.count = LETTERS, .width = 28, .heads = 2, .layers = 2, .batch = 32, .length = 16}, // As names_gpt
        {.count = LETTERS, .width = 128, .heads = 4, .layers = 4, .batch = 32, .length = 64},
        {.count = LETTERS, .width = 256, .heads = 4, .layers = 4, .batch = 16, .length = 128},
        {.count = LETTERS, .width = 384, .heads = 6, .layers = 6, .batch = 8, .length = 256},
    };
    printf("\nOne step of training a GPT:\n\n");
    printf("  width  layers  parameters        CPU   with GPU\n");
    bool same = true;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
    {
        uint32_t nparams;
        float cpu_loss, gpu_loss;
        int steps = i == 0 ? 50 : 2;
        double cpu = time_training(pool, &sizes[i], 0, steps, &nparams, &cpu_loss);
        double gpu = time_training(pool, &sizes[i], TENSOR_GPU_ALL, steps, &nparams, &gpu_loss);
        if (cpu == 0 || gpu == 0)
        {
            return EXIT_FAILURE;
        }
        printf("  %5u  %6u  %10u  %6.0f ms  %6.0f ms  %5.1f times faster\n", sizes[i].width, sizes[i].layers, nparams, cpu * 1e3, gpu * 1e3, cpu / gpu);
        fflush(stdout);
        same = same && fabsf(cpu_loss - gpu_loss) < 1e-2f;
    }

    // The size of books_gpt. Each row has the GPU do what the one before did, and
    // one more operation.
    const size_config_t books = {.count = TOKENS, .width = 256, .heads = 4, .layers = 4, .batch = 16, .length = 128};
    const struct
    {
        const char *name;
        uint32_t operation;
    } more[] = {
        {"nothing", 0},
        {"matrix multiplication", TENSOR_GPU_MATMUL},
        {"... and cross-entropy", TENSOR_GPU_CROSS_ENTROPY},
        {"... and softmax", TENSOR_GPU_SOFTMAX},
        {"... and layernorm", TENSOR_GPU_LAYERNORM},
    };
    uint32_t operations = 0, nparams;
    float first_loss = 0, loss;
    for (size_t i = 0; i < sizeof(more) / sizeof(more[0]); i++)
    {
        operations |= more[i].operation;
        double time = time_training(pool, &books, operations, 5, &nparams, &loss);
        if (time == 0)
        {
            return EXIT_FAILURE;
        }
        if (i == 0)
        {
            printf("\nOne step with %u parameters and %d different tokens:\n\n", nparams, TOKENS);
            printf("  on the GPU                   time\n");
        }
        printf("  %-23s  %5.0f ms\n", more[i].name, time * 1e3);
        fflush(stdout);
        first_loss = i == 0 ? loss : first_loss;
        same = same && fabsf(loss - first_loss) < 1e-2f;
    }
    tensor_pool_destroy(random);
    tensor_pool_destroy(pool);

    // They should all have learned the same
    printf("\nThe losses %s\n", same ? "are the same" : "are DIFFERENT");
    return same ? EXIT_SUCCESS : EXIT_FAILURE;
}
