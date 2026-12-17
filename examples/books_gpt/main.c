// Write text with a GPT trained earlier by train.c, carrying on from a prompt.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "books_gpt.h"

#define WRITE 150        // Tokens to write after each prompt
#define TEMPERATURE 0.8f // Below 1 is more careful

// Carry on from a prompt, and print it all. The network can only read LENGTH
// tokens at once, so when there are more, it forgets the first half of them.
static bool write_text(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe, const char *prompt)
{
    tensor_pool_zero(pool);
    tensor_t *t = tensor_bpe_encode(pool, bpe, prompt, strlen(prompt));
    uint32_t n = t ? tensor_nelems(t) : 0, total = n + WRITE;
    int32_t *tokens = t ? tensor_pool_alloc(pool, total * sizeof(int32_t), NULL) : NULL;
    if (tokens == NULL)
    {
        return false;
    }
    memcpy(tokens, tensor_data_int32(t), n * sizeof(int32_t));
    while (n < total)
    {
        uint32_t from = n < LENGTH ? 0 : n - LENGTH / 2; // The first it can still see
        uint32_t max = total - from < LENGTH + 1 ? total - from : LENGTH + 1;
        uint32_t now = nn_generate(pool, net, memory, tokens + from, n - from, max, -1, &(tensor_pick_t){.temperature = TEMPERATURE});
        if (now == 0)
        {
            return false;
        }
        n = from + now;
    }
    char *text = tensor_bpe_decode(pool, bpe, tokens, n);
    if (text == NULL)
    {
        return false;
    }
    printf("%s\n", text);
    return true;
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        fprintf(stderr, "usage: %s <saved network> <saved tokenizer> [prompt ...]\n", argv[0]);
        return EXIT_FAILURE;
    }
    tensor_pool_t *params = tensor_pool_create((size_t)256 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)1024 * 1024 * 1024);
    if (params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);
    nn_t *net = nn_load(params, rng, argv[1]);
    tensor_bpe_t *bpe = tensor_bpe_load(params, argv[2]);
    nn_memory_t *memory = nn_memory_create(params, net);
    if (net == NULL || bpe == NULL || memory == NULL)
    {
        return EXIT_FAILURE;
    }

    // The way a prompt is written tells the network which kind of book it's from
    char *examples[] = {"HAMLET.\n", "It was a dark night, and", "\"My dear Emma,\" said"};
    char **prompts = argc > 3 ? argv + 3 : examples;
    int nprompts = argc > 3 ? argc - 3 : (int)(sizeof(examples) / sizeof(examples[0]));
    for (int i = 0; i < nprompts; i++)
    {
        printf("%s", i > 0 ? "\n--------\n\n" : "");
        if (!write_text(step, net, memory, bpe, prompts[i]))
        {
            fprintf(stderr, "writing failed\n");
            return EXIT_FAILURE;
        }
    }
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
