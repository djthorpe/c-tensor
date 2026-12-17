// Ask GPT-2 some questions, and ask the network which train.c trained to answer them.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../gpt2/gpt2.h"
#include "instruct.h"

#define ANSWER 80 // Most tokens in an answer

int main(int argc, char **argv)
{
    // With -l, the file only has what LoRA added to GPT-2. With -p, pick tokens at random,
    // as in the sampling example.
    const char *program = argv[0];
    bool lora = argc > 1 && strcmp(argv[1], "-l") == 0;
    argc -= lora;
    argv += lora;
    const tensor_pick_t top_p = {.temperature = 0.8f, .top_p = 0.9f};
    bool sample = argc > 1 && strcmp(argv[1], "-p") == 0;
    argc -= sample;
    argv += sample;
    if (argc < 3)
    {
        fprintf(stderr, "usage: %s [-l] [-p] <gpt2.f16.gguf> <trained network> [question ...]\n", program);
        return EXIT_FAILURE;
    }
    tensor_pool_t *params = tensor_pool_create((size_t)1200 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)1024 * 1024 * 1024);
    tensor_math_rand_generator_t *rng = params ? tensor_math_rand_generator_create(params, 1) : NULL;
    if (rng == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_pool_use_grad(params, false);
    tensor_use_gpu(true);
    const tensor_pick_t *pick = sample ? &top_p : NULL;
    asked_t asked[2] = {{.pool = step, .pick = pick}, {.pool = step, .pick = pick}};
    asked[0].net = gpt2_load(params, rng, argv[1], &asked[0].bpe);
    if (lora)
    {
        asked[1].net = gpt2_load(params, rng, argv[1], &asked[1].bpe);
        asked[1].net = nn_lora_load(asked[1].net, argv[2]) ? asked[1].net : NULL;
    }
    else
    {
        asked[1].net = nn_load(params, rng, argv[2]);
        asked[1].bpe = asked[0].bpe;
    }
    for (int i = 0; i < 2; i++)
    {
        asked[i].memory = asked[i].net ? nn_memory_create(params, asked[i].net) : NULL;
        if (asked[i].memory == NULL)
        {
            return EXIT_FAILURE;
        }
    }

    char *examples[] = {
        "Name three animals which live in the sea.",
        "What is the capital of Japan?",
        "Who invented the telephone?",
        "What should I eat for breakfast?",
        "Write a sentence about the moon.",
        "What is 2 + 2?",
    };
    char **questions = argc > 3 ? argv + 3 : examples;
    int n = argc > 3 ? argc - 3 : (int)(sizeof(examples) / sizeof(examples[0]));
    for (int i = 0; i < n; i++)
    {
        printf("%s%s\n\n", i > 0 ? "--------\n\n" : "", questions[i]);
        for (int j = 0; j < 2; j++)
        {
            bool ended;
            const char *answer = instruct_answer(&asked[j], questions[i], ANSWER, &ended);
            if (answer == NULL)
            {
                return EXIT_FAILURE;
            }
            printf("[%s]\n%s%s\n\n", j == 0 ? "GPT-2" : "trained to answer", answer, ended ? "" : " ...");
        }
    }
    printf("(Written by GPT-2, and by GPT-2 after more training)\n");
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
