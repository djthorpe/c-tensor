// Train GPT-2 to answer questions. Saves the result, for main.c to ask.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tensor/bpe.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../gpt2/gpt2.h"
#include "instruct.h"

#define TIMES 1    // How many times to go through the questions
#define RATE 5e-5f // Learning rate
#define LORA_RANK 8
#define LORA_TIMES 2
#define LORA_RATE 3e-3f
#define CLIP 1.0f // The largest size of the gradients

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// It climbs in a straight line for the first twentieth of the steps, then falls along a
// cosine: see books_gpt
static float learning_rate(uint32_t step, uint32_t steps, float rate)
{
    uint32_t warmup = steps / 20 + 1;
    if (step < warmup)
    {
        return rate * (step + 1) / warmup;
    }
    float done = (float)(step - warmup) / (steps - warmup);
    return rate * 0.5f * (1 + cosf(3.14159265f * done));
}

// Put 0 to n - 1 in a random order
static void shuffle(tensor_math_rand_generator_t *rng, uint32_t *order, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
    {
        uint32_t j = (uint32_t)(tensor_math_rand_uint64(rng) % (i + 1));
        if (j != i)
        {
            order[i] = order[j];
        }
        order[j] = i;
    }
}

// Ask it everything, and print the results
static bool test(asked_t *asked, tensor_pool_t *remembered, const dolly_list_t *list, const countries_t *countries, instruct_test_t *t)
{
    // What it remembers is out of date once the weights have changed
    tensor_pool_zero(remembered);
    asked->memory = nn_memory_create(remembered, asked->net);
    if (asked->memory == NULL || !instruct_test(asked, list, countries, t))
    {
        return false;
    }
    printf("    answers people wrote   %.3f bits a letter\n", t->bits);
    printf("    stops by itself        %d of %d\n", t->ended, t->asked);
    printf("    which is which         %d of %d when in the same order as the question, %d of %d when not\n", t->right[0], t->choices, t->right[1], t->choices);
    printf("    capitals               %d of %d\n", t->capitals, t->countries);
    fflush(stdout);
    return true;
}

int main(int argc, char **argv)
{
    bool lora = argc == 6 && strcmp(argv[1], "lora") == 0;
    if (argc != 6 || (!lora && strcmp(argv[1], "all") != 0))
    {
        fprintf(stderr, "usage: %s all|lora <gpt2.f16.gguf> <network to save> <databricks-dolly-15k.jsonl> <countryInfo.txt>\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (!tensor_use_gpu(true))
    {
        printf("There's no GPU to use, so this will take very long. On a Mac with Apple silicon, add CTENSOR_METAL=ON\n");
    }

    // Room for the weights, their gradients, two averages of each for Adam, and the
    // tokenizer
    tensor_pool_t *params = tensor_pool_create((size_t)2300 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)6 * 1024 * 1024 * 1024);
    tensor_pool_t *data = tensor_pool_create((size_t)64 * 1024 * 1024);
    tensor_pool_t *remembered = tensor_pool_create((size_t)128 * 1024 * 1024);
    tensor_math_rand_generator_t *rng = params ? tensor_math_rand_generator_create(params, 1) : NULL;
    if (rng == NULL || step == NULL || data == NULL || remembered == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    // With LoRA, GPT-2's own weights have no gradients
    tensor_pool_use_grad(params, !lora);
    static countries_t countries;
    dolly_list_t list;
    rows_t rows;
    asked_t asked = {.pool = step};
    asked.net = gpt2_load(params, rng, argv[2], &asked.bpe);
    if (asked.net == NULL || (lora && !nn_lora(asked.net, LORA_RANK)) || !dolly_load(data, argv[4], &list) || !countries_load(argv[5], &countries) ||
        !rows_create(data, asked.bpe, list.train, list.ntrain, &rows))
    {
        return EXIT_FAILURE;
    }
    uint32_t *order = tensor_pool_alloc(data, (rows.n + 1) * sizeof(uint32_t), NULL);
    if (order == NULL || rows.n < ROWS)
    {
        fprintf(stderr, "out of memory, or there are too few questions\n");
        return EXIT_FAILURE;
    }

    // Plan each step ahead, as in the lazy example
    tensor_pool_lazy(step, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);
    printf("%u questions to learn from. Kept apart: %zu, and %zu with two things to tell apart\n\n  before\n", rows.n, list.ntest, list.nchoices);
    instruct_test_t before, after = {0};
    if (!test(&asked, remembered, &list, &countries, &before))
    {
        return EXIT_FAILURE;
    }

    const uint32_t times = lora ? LORA_TIMES : TIMES, each = rows.n / ROWS, steps = times * each;
    double time = 0;
    size_t peak = 0;
    for (uint32_t t = 0; t < times; t++)
    {
        shuffle(rng, order, rows.n);
        double start = now(), total = 0;
        for (uint32_t i = 0; i < each; i++)
        {
            tensor_pool_zero(step);
            tensor_t *loss = rows_loss(step, asked.net, &rows, order + i * ROWS, ROWS, true);
            if (!tensor_backward(loss) || !isfinite(nn_clip_grad(asked.net, CLIP)) || !nn_adam(asked.net, learning_rate(t * each + i, steps, lora ? LORA_RATE : RATE)))
            {
                fprintf(stderr, "training failed\n");
                return EXIT_FAILURE;
            }
            total += tensor_item(loss);
            peak = tensor_pool_peak(step) > peak ? tensor_pool_peak(step) : peak;
        }
        time += now() - start;
        printf("\n  after %u steps, %.1f minutes (training loss %.3f)\n", (t + 1) * each, time / 60, total / each);
        if (!test(&asked, remembered, &list, &countries, &after))
        {
            return EXIT_FAILURE;
        }
    }
    printf("\nMemory: %.1f GB for the network and Adam, and up to %.1f GB for each step\n", tensor_pool_used(params) / 1e9, peak / 1e9);
    if (!(after.bits < before.bits) || after.ended <= before.ended)
    {
        fprintf(stderr, "training didn't help\n");
        return EXIT_FAILURE;
    }

    // Take an earlier one away first. If saving fails, it's then clear that there's no
    // network.
    remove(argv[3]);
    bool ok = lora ? nn_lora_save(asked.net, argv[3]) : nn_save_as(asked.net, argv[3], TENSOR_FLOAT16);
    tensor_pool_destroy(remembered);
    tensor_pool_destroy(data);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
