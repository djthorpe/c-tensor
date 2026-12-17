// Write text with GPT-2, and with one which train.c trained some more, from the same
// prompts.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../gpt2/gpt2.h"

#define WRITE 80         // Tokens to write after each prompt
#define MAX_TOKENS 512   // Longest text
#define TEMPERATURE 0.8f // Below 1 is more careful

typedef struct
{
    const char *name;
    nn_t *net;
    nn_memory_t *memory;
    tensor_bpe_t *bpe;
} writer_t;

// Carry on from a prompt, and print it all
static bool write_text(tensor_pool_t *pool, const writer_t *writer, const char *prompt)
{
    tensor_pool_zero(pool);
    tensor_t *t = tensor_bpe_encode(pool, writer->bpe, prompt, strlen(prompt));
    uint32_t n = t ? tensor_nelems(t) : 0;
    if (n == 0 || n + WRITE > MAX_TOKENS)
    {
        fprintf(stderr, "the prompt is empty, or longer than %d tokens\n", MAX_TOKENS - WRITE);
        return false;
    }
    int32_t tokens[MAX_TOKENS];
    memcpy(tokens, tensor_data_int32(t), n * sizeof(int32_t));
    n = nn_generate(pool, writer->net, writer->memory, tokens, n, n + WRITE, tensor_bpe_end(writer->bpe), &(tensor_pick_t){.temperature = TEMPERATURE});
    char *text = n > 0 ? tensor_bpe_decode(pool, writer->bpe, tokens, n) : NULL;
    if (text != NULL)
    {
        printf("[%s]\n%s\n\n", writer->name, text);
    }
    return text != NULL;
}

int main(int argc, char **argv)
{
    // With -l, the file only has what LoRA added to GPT-2
    const char *program = argv[0];
    bool lora = argc > 1 && strcmp(argv[1], "-l") == 0;
    argc -= lora;
    argv += lora;
    if (argc < 3)
    {
        fprintf(stderr, "usage: %s [-l] <gpt2.f16.gguf> <trained network> [prompt ...]\n", program);
        return EXIT_FAILURE;
    }
    tensor_pool_t *params = tensor_pool_create((size_t)1200 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)1024 * 1024 * 1024);
    if (params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_pool_use_grad(params, false);
    tensor_use_gpu(true);

    // Each has the same random numbers, so only the weights are different
    writer_t writers[] = {{.name = "GPT-2"}, {.name = "after more training"}};
    writers[0].net = gpt2_load(params, tensor_math_rand_generator_create(params, 1), argv[1], &writers[0].bpe);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);
    if (lora)
    {
        writers[1].net = gpt2_load(params, rng, argv[1], &writers[1].bpe);
        writers[1].net = nn_lora_load(writers[1].net, argv[2]) ? writers[1].net : NULL;
    }
    else
    {
        writers[1].net = nn_load(params, rng, argv[2]);
        writers[1].bpe = writers[0].bpe;
    }
    for (int i = 0; i < 2; i++)
    {
        writers[i].memory = writers[i].net ? nn_memory_create(params, writers[i].net) : NULL;
        if (writers[i].memory == NULL || writers[i].bpe == NULL)
        {
            return EXIT_FAILURE;
        }
    }

    // The last two aren't like anything in the books
    char *examples[] = {"HAMLET.\n", "It was a dark night, and", "Scientists have discovered", "The inventor of the telephone was"};
    char **prompts = argc > 3 ? argv + 3 : examples;
    int nprompts = argc > 3 ? argc - 3 : (int)(sizeof(examples) / sizeof(examples[0]));
    for (int i = 0; i < nprompts; i++)
    {
        printf("%s", i > 0 ? "--------\n\n" : "");
        for (int j = 0; j < 2; j++)
        {
            if (!write_text(step, &writers[j], prompts[i]))
            {
                fprintf(stderr, "writing failed\n");
                return EXIT_FAILURE;
            }
        }
    }
    printf("(Written by GPT-2, and by GPT-2 after more training)\n");
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
