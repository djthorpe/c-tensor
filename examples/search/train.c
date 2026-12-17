// Train GPT-2 to turn a question, and the paragraph which answers it, into similar rows
// of numbers. Saves what LoRA added, for main.c to search with.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <tensor/bpe.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../gpt2/gpt2.h"
#include "search.h"
#include "squad.h"

#define STEPS 1000
#define PAIRS 32      // Questions in each step, with their paragraphs
#define SHARPEN 20.0f // What to multiply how alike they are by, before softmax
#define LORA_RANK 8
#define RATE 3e-3f // Learning rate
#define CLIP 1.0f  // The largest size of the gradients

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// It climbs in a straight line for the first twentieth of the steps, then falls along a
// cosine: see books_gpt
static float learning_rate(uint32_t step)
{
    const uint32_t warmup = STEPS / 20;
    if (step < warmup)
    {
        return RATE * (step + 1) / warmup;
    }
    return RATE * 0.5f * (1 + cosf(3.14159265f * (step - warmup) / (STEPS - warmup)));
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

// Each question has to pick its own paragraph, out of all those in this step. So the
// label for question i is i.
static tensor_t *pairs_loss(tensor_pool_t *pool, nn_t *net, tensor_bpe_t *bpe, tensor_math_rand_generator_t *rng, const squad_t *squad, const uint32_t *order)
{
    const char *questions[PAIRS], *paragraphs[PAIRS];
    int32_t labels[PAIRS];
    for (uint32_t i = 0; i < PAIRS; i++)
    {
        const paragraph_t *p = &squad->paragraphs[order[i]];
        paragraphs[i] = p->text;
        questions[i] = squad->questions[p->first + tensor_math_rand_uint64(rng) % p->n].text;
        labels[i] = (int32_t)i;
    }
    tensor_t *alike = meaning_compare(pool, meaning_create(pool, net, bpe, questions, PAIRS, true), meaning_create(pool, net, bpe, paragraphs, PAIRS, true));
    return alike ? tensor_cross_entropy(pool, tensor_mul(pool, alike, tensor_scalar(pool, SHARPEN)), tensor_create_int32(pool, (uint32_t[]){PAIRS, 0}, labels)) : NULL;
}

// How often it finds the right paragraph. Returns -1 on error.
static int test(tensor_pool_t *data, tensor_pool_t *step, nn_t *net, tensor_bpe_t *bpe, const squad_t *squad)
{
    const size_t used = tensor_pool_used(data);
    search_t search;
    found_t found[SPLITS];
    if (!search_create(data, step, net, bpe, squad, &search) || !search_questions(data, step, net, bpe, &search) || !search_test(&search, found))
    {
        return -1;
    }
    const uint32_t n = found[0].n, first = found[0].first[BY_MEANING], five = found[0].five[BY_MEANING];
    printf("  the right paragraph is first for %u of %u questions (%.0f%%), and in the best five for %u (%.0f%%)\n", first, n, 100.0 * first / n, five, 100.0 * five / n);
    fflush(stdout);
    tensor_pool_rewind(data, used);
    return (int)first;
}

int main(int argc, char **argv)
{
    if (argc != 5)
    {
        fprintf(stderr, "usage: %s <gpt2.f16.gguf> <file to save> <train-v1.1.json> <dev-v1.1.json>\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (!tensor_use_gpu(true))
    {
        printf("There's no GPU to use, so this will take very long. On a Mac with Apple silicon, add CTENSOR_METAL=ON\n");
    }
    tensor_pool_t *params = tensor_pool_create((size_t)640 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)8 * 1024 * 1024 * 1024);
    tensor_pool_t *data = tensor_pool_create((size_t)256 * 1024 * 1024);
    tensor_math_rand_generator_t *rng = params ? tensor_math_rand_generator_create(params, 1) : NULL;
    if (rng == NULL || step == NULL || data == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    // GPT-2's own weights have no gradients. Only what LoRA adds is trained.
    tensor_pool_use_grad(params, false);
    static squad_t train, dev;
    tensor_bpe_t *bpe;
    nn_t *net = gpt2_load_rows(params, rng, argv[1], &bpe);
    if (net == NULL || !nn_lora(net, LORA_RANK) || !squad_load(data, argv[3], &train) || !squad_load(data, argv[4], &dev))
    {
        return EXIT_FAILURE;
    }

    // Leave out any paragraphs without questions
    uint32_t n = 0;
    for (uint32_t i = 0; i < train.nparagraphs; i++)
    {
        if (train.paragraphs[i].n > 0)
        {
            train.paragraphs[n++] = train.paragraphs[i];
        }
    }
    uint32_t *order = tensor_pool_alloc(data, (n + 1) * sizeof(uint32_t), NULL);
    if (order == NULL || n < PAIRS)
    {
        fprintf(stderr, "out of memory, or there are too few paragraphs\n");
        return EXIT_FAILURE;
    }

    // Plan each step ahead, as in the lazy example
    tensor_pool_lazy(step, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);
    printf("%u paragraphs to learn from, with %u questions. To search afterwards: %u, with %u.\n\nbefore\n", n, train.nquestions, dev.nparagraphs, dev.nquestions);
    const int before = test(data, step, net, bpe, &dev);
    if (before < 0)
    {
        return EXIT_FAILURE;
    }

    printf("\n");
    const double start = now();
    double total = 0;
    size_t peak = 0;
    uint32_t at = n;
    for (uint32_t i = 0; i < STEPS; i++)
    {
        if (at + PAIRS > n)
        {
            shuffle(rng, order, n);
            at = 0;
        }
        tensor_pool_zero(step);
        tensor_t *loss = pairs_loss(step, net, bpe, rng, &train, order + at);
        at += PAIRS;
        if (!tensor_backward(loss) || !isfinite(nn_clip_grad(net, CLIP)) || !nn_adam(net, learning_rate(i)))
        {
            fprintf(stderr, "training failed\n");
            return EXIT_FAILURE;
        }
        total += tensor_item(loss);
        peak = tensor_pool_peak(step) > peak ? tensor_pool_peak(step) : peak;
        if ((i + 1) % 100 == 0)
        {
            printf("step %4u  loss %.3f  %.1f minutes\n", i + 1, total / 100, (now() - start) / 60);
            fflush(stdout);
            total = 0;
        }
    }
    printf("\nafter\n");
    const int after = test(data, step, net, bpe, &dev);
    printf("\nMemory: %.1f GB for the network, and up to %.1f GB for each step\n", tensor_pool_used(params) / 1e9, peak / 1e9);
    if (after <= before)
    {
        fprintf(stderr, "training didn't help\n");
        return EXIT_FAILURE;
    }

    // Take an earlier one away first. If saving fails, it's then clear that there isn't
    // one.
    remove(argv[2]);
    bool ok = nn_lora_save(net, argv[2]);
    tensor_pool_destroy(data);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
