// Write the same text twice with the GPT trained on books: first reading
// everything again for each new token, then remembering what's been read. It
// should be the same text, in less time and memory.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../books_gpt/books_gpt.h"

#define PROMPT "It was a dark night, and"
#define TEMPERATURE 0.8f
#define TIMES 20 // Write it this many times, and take the mean

typedef struct
{
    int32_t tokens[TIMES][LENGTH + 1];
    double seconds[LENGTH + 1]; // To write each one
    size_t memory;              // The most the pool needed
} result_t;

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// Fill up all the positions, one token at a time
static bool write_text(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, int32_t *tokens, uint32_t n, result_t *result)
{
    tensor_pool_zero(pool);
    for (; n <= LENGTH; n++)
    {
        double start = now();
        if (nn_generate(pool, net, memory, tokens, n, n + 1, -1, &(tensor_pick_t){.temperature = TEMPERATURE}) != n + 1)
        {
            return false;
        }
        result->seconds[n] += (now() - start) / TIMES;
    }
    result->memory = tensor_pool_peak(pool);
    return true;
}

static double megabytes(size_t size)
{
    return (double)size / (1024 * 1024);
}

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        fprintf(stderr, "usage: %s <saved network> <saved tokenizer>\n", argv[0]);
        return EXIT_FAILURE;
    }
    tensor_pool_t *params = tensor_pool_create((size_t)256 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)512 * 1024 * 1024);
    if (params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_bpe_t *bpe = tensor_bpe_load(params, argv[2]);
    tensor_t *prompt = bpe ? tensor_bpe_encode(params, bpe, PROMPT, strlen(PROMPT)) : NULL;
    if (prompt == NULL)
    {
        return EXIT_FAILURE;
    }
    uint32_t n = tensor_nelems(prompt);

    // How much gradients would add, if there were any. This uses some random
    // numbers for dropout, so it has a copy of the network to itself.
    nn_t *net = nn_load(params, tensor_math_rand_generator_create(params, 1), argv[1]);
    tensor_t *x = tensor_create_int32(params, (uint32_t[]){1, LENGTH, 0}, NULL);
    if (nn_forward_train(step, net, x) == NULL)
    {
        return EXIT_FAILURE;
    }
    size_t training = tensor_pool_peak(step);
    tensor_pool_zero(step);
    nn_forward(step, net, x);
    printf("Memory to read %d tokens:\n\n", LENGTH);
    printf("  with gradients     %5.1f MB\n", megabytes(training));
    printf("  without            %5.1f MB\n\n", megabytes(tensor_pool_peak(step)));

    // Two copies of the network, which pick the same random numbers
    static result_t results[2];
    size_t remembered = 0;
    for (int i = 0; i < 2; i++)
    {
        net = nn_load(params, tensor_math_rand_generator_create(params, 1), argv[1]);
        if (net == NULL)
        {
            return EXIT_FAILURE;
        }
        for (int j = 0; j < TIMES; j++)
        {
            // Start with an empty memory each time
            size_t used = tensor_pool_used(params);
            nn_memory_t *memory = i == 1 ? nn_memory_create(params, net) : NULL;
            remembered = tensor_pool_used(params) - used;
            memcpy(results[i].tokens[j], tensor_data_int32(prompt), n * sizeof(int32_t));
            if ((i == 1 && memory == NULL) || !write_text(step, net, memory, results[i].tokens[j], n, &results[i]))
            {
                fprintf(stderr, "writing failed\n");
                return EXIT_FAILURE;
            }
            tensor_pool_rewind(params, used);
        }
    }

    const result_t *a = &results[0], *b = &results[1];
    printf("Time to write one token:\n\n");
    printf("  tokens so far   reading everything   remembering\n");
    for (uint32_t i = 8; i <= LENGTH; i *= 2)
    {
        printf("  %13u   %15.2f ms   %8.2f ms\n", i, a->seconds[i] * 1e3, b->seconds[i] * 1e3);
    }
    double totals[2] = {0};
    for (uint32_t i = n; i <= LENGTH; i++)
    {
        totals[0] += a->seconds[i];
        totals[1] += b->seconds[i];
    }
    printf("\n  all %u tokens   %15.0f ms   %8.0f ms, %.1f times faster\n", LENGTH + 1 - n, totals[0] * 1e3, totals[1] * 1e3, totals[0] / totals[1]);
    printf("  memory needed   %15.1f MB   %8.1f MB, and %.1f MB to remember\n", megabytes(a->memory), megabytes(b->memory), megabytes(remembered));

    bool same = memcmp(a->tokens, b->tokens, sizeof(a->tokens)) == 0;
    char *text = tensor_bpe_decode(params, bpe, b->tokens[0], LENGTH + 1);
    printf("\nAll %d texts are %s. This is the first:\n\n%s\n", TIMES, same ? "the same" : "DIFFERENT", text ? text : "");
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return same ? EXIT_SUCCESS : EXIT_FAILURE;
}
