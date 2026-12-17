// Write text with GPT-2, using the weights which OpenAI published in 2019.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "gpt2.h"

#define WRITE 100        // Tokens to write after each prompt
#define MAX_TOKENS 512   // Longest text. GPT-2 can read 1,024, but that needs a larger pool.
#define TEMPERATURE 0.8f // Below 1 is more careful
#define BEST 5           // Guesses to show

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// Print some text as its tokens
static bool show_tokens(tensor_pool_t *pool, tensor_bpe_t *bpe, const char *text)
{
    tensor_pool_zero(pool);
    tensor_t *t = tensor_bpe_encode(pool, bpe, text, strlen(text));
    if (t == NULL)
    {
        return false;
    }
    printf("  ");
    for (uint32_t i = 0; i < tensor_nelems(t); i++)
    {
        printf("%s%s", i > 0 ? "|" : "", tensor_bpe_token(bpe, tensor_data_int32(t)[i], NULL));
    }
    printf("\n  %zu letters, %u tokens:", strlen(text), tensor_nelems(t));
    for (uint32_t i = 0; i < tensor_nelems(t); i++)
    {
        printf(" %d", tensor_data_int32(t)[i]);
    }
    printf("\n\n");
    return true;
}

// Print the likeliest tokens to come next
static bool show_best(tensor_pool_t *pool, nn_t *net, tensor_bpe_t *bpe, const char *text)
{
    tensor_pool_zero(pool);
    tensor_t *t = tensor_bpe_encode(pool, bpe, text, strlen(text));
    uint32_t n = t ? tensor_nelems(t) : 0, count = tensor_bpe_count(bpe);
    tensor_t *scores = t ? nn_forward(pool, net, tensor_reshape(pool, t, (uint32_t[]){1, n, 0})) : NULL;
    tensor_t *chances = scores ? tensor_softmax(pool, tensor_slice(pool, tensor_reshape(pool, scores, (uint32_t[]){n, count, 0}), n - 1, 1)) : NULL;
    if (!tensor_run(chances))
    {
        return false;
    }
    printf("  \"%s\"\n   ", text);
    float *chance = tensor_data(chances);
    for (int i = 0; i < BEST; i++)
    {
        uint32_t best = 0;
        for (uint32_t j = 1; j < count; j++)
        {
            best = chance[j] > chance[best] ? j : best;
        }
        printf(" \"%s\" %.0f%% ", tensor_bpe_token(bpe, (int32_t)best, NULL), 100 * chance[best]);
        chance[best] = -1; // So that the next one is found
    }
    printf("\n\n");
    return true;
}

// Carry on from a prompt, and print it all. Adds the tokens written to count, and
// the time they took to time.
static bool write_text(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe, const char *prompt, uint32_t *count, double *time)
{
    tensor_pool_zero(pool);
    tensor_t *t = tensor_bpe_encode(pool, bpe, prompt, strlen(prompt));
    uint32_t n = t ? tensor_nelems(t) : 0;
    if (n == 0 || n + WRITE > MAX_TOKENS)
    {
        fprintf(stderr, "the prompt is empty, or longer than %d tokens\n", MAX_TOKENS - WRITE);
        return false;
    }
    int32_t tokens[MAX_TOKENS];
    memcpy(tokens, tensor_data_int32(t), n * sizeof(int32_t));
    double start = now();
    uint32_t total = nn_generate(pool, net, memory, tokens, n, n + WRITE, tensor_bpe_end(bpe), &(tensor_pick_t){.temperature = TEMPERATURE});
    *time += now() - start;
    *count += total - n;
    char *text = total > 0 ? tensor_bpe_decode(pool, bpe, tokens, total) : NULL;
    if (text != NULL)
    {
        printf("%s\n", text);
    }
    return text != NULL;
}

int main(int argc, char **argv)
{
    // How many bits to store each weight in
    const char *bits = "32";
    if (argc > 2 && strcmp(argv[1], "-b") == 0)
    {
        bits = argv[2];
        argc -= 2;
        argv += 2;
    }
    tensor_dtype_t dtype = strcmp(bits, "16") == 0 ? TENSOR_FLOAT16 : strcmp(bits, "8") == 0 ? TENSOR_Q8 : strcmp(bits, "4") == 0 ? TENSOR_Q4 : TENSOR_FLOAT32;
    if (argc < 2 || (dtype == TENSOR_FLOAT32 && strcmp(bits, "32") != 0))
    {
        fprintf(stderr, "usage: gpt2 [-b 32|16|8|4] <gpt2.f16.gguf> [prompt ...]\n");
        return EXIT_FAILURE;
    }
    tensor_pool_t *params = tensor_pool_create((size_t)640 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)2048 * 1024 * 1024);
    if (params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    // It isn't trained here, so don't make room for gradients
    tensor_pool_use_grad(params, false);
    tensor_use_gpu(true);
    double start = now();
    tensor_bpe_t *bpe = NULL;
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);
    nn_t *net = dtype == TENSOR_FLOAT32 ? gpt2_load(params, rng, argv[1], &bpe) : gpt2_load_packed(params, rng, argv[1], dtype, &bpe);
    nn_memory_t *memory = net ? nn_memory_create(params, net) : NULL;
    if (memory == NULL)
    {
        return EXIT_FAILURE;
    }
    if (argc == 2)
    {
        nn_print(net);
        printf("  loaded in %.1f seconds, %zu MB of memory\n", now() - start, tensor_pool_used(params) / 1000000);
        printf("\nText as tokens:\n\n");
        bool ok = show_tokens(step, bpe, "It was the best of times, it was the worst of times") && show_tokens(step, bpe, "My smartphone needs charging.");
        printf("What comes next:\n\n");

        // Plan ahead, as in the lazy example
        tensor_pool_lazy(step, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);
        ok = ok && show_best(step, net, bpe, "The capital of France is") && show_best(step, net, bpe, "She opened the door and") &&
             show_best(step, net, bpe, "2, 4, 6, 8,") && show_best(step, net, bpe, "for (int i = 0; i <") &&
             show_best(step, net, bpe, "The capital of Australia is the city of") &&
             show_best(step, net, bpe, "Canberra is the capital of Australia. The capital of Australia is the city of");
        tensor_pool_lazy(step, 0);
        if (!ok)
        {
            fprintf(stderr, "reading failed\n");
            return EXIT_FAILURE;
        }
        printf("Carrying on from a few words:\n\n");
    }

    char *examples[] = {"The old lighthouse keeper", "Scientists have discovered", "How to make bread:\n\n1."};
    char **prompts = argc > 2 ? argv + 2 : examples;
    int nprompts = argc > 2 ? argc - 2 : (int)(sizeof(examples) / sizeof(examples[0]));
    uint32_t count = 0;
    double time = 0;
    for (int i = 0; i < nprompts; i++)
    {
        printf("%s", i > 0 ? "\n--------\n\n" : "");
        if (!write_text(step, net, memory, bpe, prompts[i], &count, &time))
        {
            fprintf(stderr, "writing failed\n");
            return EXIT_FAILURE;
        }
    }
    printf("\n(Written by GPT-2: %u tokens, %.0f a second)\n", count, count / time);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
