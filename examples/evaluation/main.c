// Ask GPT-2, after the training in the instruct example, and SmolLM2 the same questions.
// They're the same size, but SmolLM2 is five years younger.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "chat.h"
#include "llama.h"
#include "evaluation.h"

#define LONGEST 640 // Most tokens SmolLM2 has to read at once
#define ANSWER 100 // Most tokens in an answer

int main(int argc, char **argv)
{
    // With -t, measure. With -v too, print every answer.
    const char *program = argv[0];
    bool test = false, print = false;
    while (argc > 1 && argv[1][0] == '-')
    {
        test = test || argv[1][1] == 't';
        print = print || argv[1][1] == 'v';
        argc--;
        argv++;
    }
    if (argc < 6)
    {
        fprintf(stderr, "usage: %s [-t] [-v] <gpt2.f16.gguf> <trained network> <SmolLM2-135M-Instruct-f16.gguf> <countryInfo.txt> <dev-v1.1.json> [question ...]\n", program);
        return EXIT_FAILURE;
    }
    tensor_use_gpu(true);
    tensor_pool_t *params = tensor_pool_create((size_t)1400 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)1024 * 1024 * 1024);
    tensor_pool_t *work = tensor_pool_create((size_t)400 * 1024 * 1024);
    tensor_math_rand_generator_t *rng = params ? tensor_math_rand_generator_create(params, 1) : NULL;
    if (rng == NULL || step == NULL || work == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_pool_use_grad(params, false);
    tensor_pool_lazy(step, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);

    // Only the tokenizer is needed from GPT-2's own file
    model_t models[MODELS] = {
        {.name = "GPT-2", .asked = {.pool = step}, .answer = instruct_answer, .before = " "},
        {.name = "SmolLM2", .asked = {.pool = step}, .answer = chat_answer, .before = ""},
    };
    asked_t *gpt2 = &models[0].asked, *smol = &models[1].asked;
    tensor_gguf_t *file = tensor_gguf_read(work, argv[1]);
    gpt2->bpe = file ? tensor_bpe_from_gguf(params, file) : NULL;
    gpt2->net = gpt2->bpe ? nn_load(params, rng, argv[2]) : NULL;
    smol->net = gpt2->net ? llama_load(params, rng, argv[3], LONGEST, &smol->bpe) : NULL;
    for (int m = 0; m < MODELS && smol->net != NULL; m++)
    {
        models[m].asked.memory = nn_memory_create(params, models[m].asked.net);
    }
    if (gpt2->memory == NULL || smol->memory == NULL)
    {
        return EXIT_FAILURE;
    }
    if (test)
    {
        static countries_t countries;
        static squad_t squad;
        tensor_pool_t *data = tensor_pool_create((size_t)128 * 1024 * 1024);
        if (data == NULL)
        {
            fprintf(stderr, "out of memory\n");
            return EXIT_FAILURE;
        }
        return countries_load(argv[4], &countries) && squad_load(data, argv[5], &squad) && evaluation_test(models, work, &countries, &squad, print) ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    const char *examples[] = {
        "What is the capital of Australia?",
        "Which continent is Bangladesh in?",
        "Describe a cat in JSON, with its name, age and colour.",
        "What is 23 * 17?",
        "What is the capital of Wakanda?",
        "Why is the sky blue?",
    };
    const char **questions = argc > 6 ? (const char **)argv + 6 : examples;
    const int n = argc > 6 ? argc - 6 : (int)(sizeof(examples) / sizeof(examples[0]));
    for (int i = 0; i < n; i++)
    {
        printf("%s%s\n\n", i > 0 ? "--------\n\n" : "", questions[i]);
        for (int m = 0; m < MODELS; m++)
        {
            bool ended;
            const char *answer = model_ask(&models[m], work, questions[i], NULL, ANSWER, &ended);
            if (answer == NULL)
            {
                return EXIT_FAILURE;
            }
            printf("[%s]\n%s%s\n\n", models[m].name, answer, ended ? "" : " ...");
            fflush(stdout);
        }
    }
    tensor_pool_destroy(work);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
