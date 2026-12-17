// Teach the network from the instruct example to use two tools, and save it

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "tools.h"

#define EXAMPLES 6000 // Questions which need a tool
#define FEW 4         // Wordings of each question, with few
#define RATE 3e-5f    // Learning rate
#define CLIP 1.0f     // The largest size of the gradients

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// The kinds of question, in every 12
static const kind_t mix[12] = {KIND_SUM, KIND_SUM, KIND_SUM, KIND_SUM, KIND_STORY, KIND_STORY, KIND_STORY, KIND_CAPITAL, KIND_CAPITAL, KIND_PEOPLE, KIND_PEOPLE, KIND_UNKNOWN};

int main(int argc, char **argv)
{
    const char *program = argv[0];
    const bool few = argc > 1 && strcmp(argv[1], "few") == 0;
    argc -= few;
    argv += few;
    if (argc != 6)
    {
        fprintf(stderr, "usage: %s [few] <gpt2.f16.gguf> <network from instruct> <network to save> <databricks-dolly-15k.jsonl> <countryInfo.txt>\n", program);
        return EXIT_FAILURE;
    }
    if (!tensor_use_gpu(true))
    {
        printf("There's no GPU to use, so this will take very long. On a Mac with Apple silicon, add CTENSOR_METAL=ON\n");
    }
    tensor_pool_t *data = tensor_pool_create((size_t)128 * 1024 * 1024);
    tensor_pool_t *params = tensor_pool_create((size_t)2600 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)6 * 1024 * 1024 * 1024);
    tensor_math_rand_generator_t *rng = data ? tensor_math_rand_generator_create(data, 1) : NULL;
    static countries_t countries;
    dolly_list_t list;
    tensor_gguf_t *file = rng && params && step ? tensor_gguf_read(params, argv[1]) : NULL;
    tensor_bpe_t *bpe = file ? tensor_bpe_from_gguf(data, file) : NULL;
    if (bpe == NULL || !dolly_load(data, argv[4], &list) || !countries_load(argv[5], &countries))
    {
        fprintf(stderr, "can't load everything\n");
        return EXIT_FAILURE;
    }
    tensor_pool_zero(params);
    nn_t *net = nn_load_unpacked(params, rng, argv[2]);
    lesson_t *lessons = tensor_pool_alloc(data, (EXAMPLES + list.ntrain) * sizeof(lesson_t), NULL), **order = tensor_pool_alloc(data, (EXAMPLES + list.ntrain) * sizeof(lesson_t *), NULL);
    if (net == NULL || lessons == NULL || order == NULL)
    {
        return EXIT_FAILURE;
    }

    // Half of the questions need a tool. The others are from Dolly, as in instruct.
    uint32_t n = 0, made = 0;
    for (size_t i = 0; i < EXAMPLES + list.ntrain; i++)
    {
        static example_t e;
        if (i < EXAMPLES)
        {
            example_create(rng, &countries, mix[i % 12], false, 0, few ? FEW : 0, &e);
        }
        else
        {
            const dolly_t *d = &list.train[i - EXAMPLES];
            e = (example_t){.kind = KIND_NONE};
            if (strlen(d->question) >= sizeof(e.question) || strlen(d->answer) >= sizeof(e.answer))
            {
                continue;
            }
            strcpy(e.question, d->question);
            strcpy(e.answer, d->answer);
        }
        if (lesson_create(step, bpe, &e, &lessons[n]))
        {
            made += i < EXAMPLES;
            order[n] = &lessons[n];
            n++;
        }
    }
    for (uint32_t i = n - 1; i > 0; i--)
    {
        const uint32_t j = (uint32_t)(tensor_math_rand_uint64(rng) % (i + 1));
        lesson_t *other = order[i];
        order[i] = order[j];
        order[j] = other;
    }
    printf("%u questions which need a tool, and %u which don't\n", made, n - made);
    tensor_pool_lazy(step, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);
    const uint32_t steps = n / ROWS;
    const double start = now();
    double total = 0;
    for (uint32_t i = 0; i < steps; i++)
    {
        tensor_pool_zero(step);
        tensor_t *loss = lessons_loss(step, net, order + (size_t)i * ROWS, ROWS);

        // It climbs for twenty steps, and then falls in a straight line
        const float rate = RATE * fminf(1, (i + 1) / 20.0f) * (1 - (float)i / steps);
        if (!tensor_backward(loss) || !isfinite(nn_clip_grad(net, CLIP)) || !nn_adam(net, rate))
        {
            fprintf(stderr, "training failed\n");
            return EXIT_FAILURE;
        }
        total += tensor_item(loss);
        if ((i + 1) % 50 == 0)
        {
            printf("step %4u  loss %.3f  %.1f minutes\n", i + 1, total / 50, (now() - start) / 60);
            fflush(stdout);
            total = 0;
        }
    }
    remove(argv[3]);
    const bool ok = nn_save_as(net, argv[3], TENSOR_FLOAT16);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
