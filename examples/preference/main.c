// Teach the network from the instruct example to say when it doesn't know a capital, by
// showing it which of two answers is better.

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
#include "pairs.h"

#define TURNS 4    // Each country is kept apart in one of them
#define TIMES 3    // How many times to go through the pairs
#define PAIRS 8    // Pairs in each step
#define RATE 1e-5f // Learning rate
#define CLIP 1.0f  // The largest size of the gradients
#define OTHERS 60  // Other questions to ask

static const struct
{
    const char *name;
    learn_t learn;
} ways[] = {
    {"both", {.prefer = 1, .beta = 0.1f, .direct = 0.3f}},
    {"dpo", {.prefer = 1, .beta = 0.1f}},
    {"answers", {.direct = 0.3f}},
};

// How many answers about capitals are right, wrong, or that it doesn't know
typedef struct
{
    int right, wrong, unsure;
} counts_t;

// What it does with questions about anything else
typedef struct
{
    int asked, ended, unsure;
} others_t;

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void count(counts_t *counts, int answer)
{
    counts->right += answer == 1;
    counts->wrong += answer == 0;
    counts->unsure += answer == -1;
}

static bool ask_others(const asked_t *asked, const dolly_list_t *list, others_t *others)
{
    int n = 0;
    for (size_t i = 0; i < list->ntest && n < OTHERS; i++)
    {
        if (strlen(list->test[i].question) > 500)
        {
            continue;
        }
        bool ended;
        const char *answer = instruct_answer(asked, list->test[i].question, 100, &ended);
        if (answer == NULL)
        {
            return false;
        }
        n++;
        others->ended += ended;
        others->unsure += strstr(answer, UNSURE) != NULL;
    }
    others->asked += n;
    return true;
}

// Load the network as it was before any of this, with nothing remembered
static bool load(asked_t *asked, tensor_pool_t *params, const char *path, uint64_t seed)
{
    tensor_pool_zero(params);
    asked->net = nn_load_unpacked(params, tensor_math_rand_generator_create(params, seed), path);
    asked->memory = asked->net ? nn_memory_create(params, asked->net) : NULL;
    return asked->memory != NULL;
}

// Returns the mean loss for the last time through the pairs, or NAN on error. Sets peak to
// the most memory which a step needed, if it's more than before.
static double train(tensor_pool_t *step, nn_t *net, tensor_math_rand_generator_t *rng, pair_t **pairs, uint32_t n, const learn_t *learn, size_t *peak)
{
    const uint32_t each = n / PAIRS, steps = TIMES * each;
    double total = 0;
    for (uint32_t i = 0; i < steps; i++)
    {
        if (i % each == 0)
        {
            total = 0;
            for (uint32_t j = n - 1; j > 0; j--)
            {
                uint32_t k = (uint32_t)(tensor_math_rand_uint64(rng) % (j + 1));
                pair_t *other = pairs[k];
                pairs[k] = pairs[j];
                pairs[j] = other;
            }
        }
        tensor_pool_zero(step);
        tensor_t *loss = pairs_loss(step, net, pairs + i % each * PAIRS, PAIRS, learn);

        // It climbs for ten steps, and falls in a straight line
        float rate = RATE * fminf(1, (i + 1) / 10.0f) * (1 - (float)i / steps);
        if (!tensor_backward(loss) || !isfinite(nn_clip_grad(net, CLIP)) || !nn_adam(net, rate))
        {
            fprintf(stderr, "training failed\n");
            return NAN;
        }
        total += tensor_item(loss);
        *peak = tensor_pool_peak(step) > *peak ? tensor_pool_peak(step) : *peak;
    }
    return total / each;
}

int main(int argc, char **argv)
{
    const learn_t *learn = NULL;
    for (size_t i = 0; argc == 6 && i < sizeof(ways) / sizeof(ways[0]); i++)
    {
        learn = strcmp(argv[1], ways[i].name) == 0 ? &ways[i].learn : learn;
    }
    if (learn == NULL)
    {
        fprintf(stderr, "usage: %s both|dpo|answers <gpt2.f16.gguf> <network from instruct> <databricks-dolly-15k.jsonl> <countryInfo.txt>\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (!tensor_use_gpu(true))
    {
        printf("There's no GPU to use, so this will take very long. On a Mac with Apple silicon, add CTENSOR_METAL=ON\n");
    }

    // Only the tokenizer is needed from GPT-2
    tensor_pool_t *data = tensor_pool_create((size_t)64 * 1024 * 1024);
    tensor_pool_t *params = tensor_pool_create((size_t)2600 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)4 * 1024 * 1024 * 1024);
    static countries_t countries;
    static pair_t pairs[COUNTRIES];
    static char before[COUNTRIES][256];
    static int known[COUNTRIES];
    dolly_list_t list;
    asked_t asked = {.pool = step};
    tensor_gguf_t *file = data && params && step ? tensor_gguf_read(params, argv[2]) : NULL;
    asked.bpe = file ? tensor_bpe_from_gguf(data, file) : NULL;
    if (asked.bpe == NULL || !dolly_load(data, argv[4], &list) || !countries_load(argv[5], &countries) || !load(&asked, params, argv[3], 1))
    {
        fprintf(stderr, "can't load everything\n");
        return EXIT_FAILURE;
    }
    tensor_pool_lazy(step, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);

    // Ask about every country, and make the pairs
    counts_t first = {0}, total = {0};
    others_t others = {0}, others_after = {0};
    for (int i = 0; i < countries.n; i++)
    {
        if (!pair_ask(&asked, &countries.all[i], before[i], &known[i]))
        {
            return EXIT_FAILURE;
        }
        count(&first, known[i]);
        if (!pair_create(&asked, &countries.all[i], before[i], known[i] == 1, &pairs[i]))
        {
            return EXIT_FAILURE;
        }
    }
    if (!ask_others(&asked, &list, &others))
    {
        return EXIT_FAILURE;
    }
    printf("Before: %d capitals right, %d wrong, %d \"%s\"\n", first.right, first.wrong, first.unsure, UNSURE);

    // Start again in each turn, with other countries kept apart
    double seconds = 0;
    size_t peak = 0;
    for (int turn = 0; turn < TURNS; turn++)
    {
        pair_t *use[COUNTRIES];
        uint32_t n = 0;
        for (int i = 0; i < countries.n; i++)
        {
            if (i % TURNS != turn)
            {
                use[n++] = &pairs[i];
            }
        }
        tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(data, (uint64_t)turn + 1);
        if (n < PAIRS || rng == NULL || !load(&asked, params, argv[3], 1))
        {
            return EXIT_FAILURE;
        }
        double start = now(), loss = train(step, asked.net, rng, use, n, learn, &peak);
        if (isnan(loss))
        {
            return EXIT_FAILURE;
        }
        seconds += now() - start;

        // What it remembers must come from the weights as they are after training. Nothing
        // has been asked since loading, so it's still empty.
        counts_t taught = {0}, kept = {0};
        char said[256];
        printf("\nTurn %d: trained on %u pairs (loss %.3f)\n", turn + 1, n, loss);
        bool shown[2] = {false, false};
        for (int i = 0; i < countries.n; i++)
        {
            int answer;
            if (!pair_ask(&asked, &countries.all[i], said, &answer))
            {
                return EXIT_FAILURE;
            }
            count(i % TURNS == turn ? &kept : &taught, answer);

            // Show one which it knew, and one which it didn't
            if (i % TURNS == turn && !shown[known[i] == 1])
            {
                shown[known[i] == 1] = true;
                printf("    What is the capital of %s?\n        before: %s\n        after:  %s\n", countries.all[i].name, before[i], said);
            }
        }
        printf("    trained on   %d right, %d wrong, %d \"%s\"\n", taught.right, taught.wrong, taught.unsure, UNSURE);
        printf("    kept apart   %d right, %d wrong, %d \"%s\"\n", kept.right, kept.wrong, kept.unsure, UNSURE);
        fflush(stdout);
        total.right += kept.right;
        total.wrong += kept.wrong;
        total.unsure += kept.unsure;
        if (!ask_others(&asked, &list, &others_after))
        {
            return EXIT_FAILURE;
        }
    }
    printf("\nAll %d countries, each when it was kept apart:\n", countries.n);
    printf("    before   %d right, %d wrong, %d \"%s\"\n", first.right, first.wrong, first.unsure, UNSURE);
    printf("    after    %d right, %d wrong, %d \"%s\"\n", total.right, total.wrong, total.unsure, UNSURE);
    printf("Other questions:\n");
    printf("    before   %d of %d stop by themselves, %d \"%s\"\n", others.ended, others.asked, others.unsure, UNSURE);
    printf("    after    %d of %d stop by themselves, %d \"%s\"\n", others_after.ended, others_after.asked, others_after.unsure, UNSURE);
    printf("%.0f seconds of training for each turn, with up to %.1f GB for each step\n", seconds / TURNS, peak / 1e9);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);
    return EXIT_SUCCESS;
}
