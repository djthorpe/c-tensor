// Write with GPT-2, picking the next token in several ways, and compare the results with
// what people wrote.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../finetune/facts.h"
#include "../gpt2/gpt2.h"

#define SHOW 70        // Tokens to write after the prompt
#define TOP_K 40       // For all of the examples
#define TOP_P 0.9f
#define READ 48        // Tokens to start from, in each passage of an article
#define WRITE 150      // Tokens to write after them
#define PASSAGES 8     // Most from each article
#define RUN 4          // Tokens in a row which count as a repeat
#define CAPITAL 8      // Most tokens in the name of a capital
#define MAX_TOKENS 512 // Longest text

static const struct
{
    const char *name;
    tensor_pick_t pick;
} ways[] = {
    {"the likeliest", {0}},
    {"the likeliest, repeat 3", {.repeat = 3}},
    {"temperature 0.8", {.temperature = 0.8f}},
    {"top_k 40", {.temperature = 1, .top_k = TOP_K}},
    {"top_p 0.9", {.temperature = 1, .top_p = TOP_P}},
    {"any, by its chance", {.temperature = 1}},
    {"temperature 0.8, top_p 0.9", {.temperature = 0.8f, .top_p = TOP_P}},
};
#define WAYS (sizeof(ways) / sizeof(ways[0]))

typedef struct
{
    tensor_pool_t *pool; // Zeroed for each text
    nn_t *net;
    nn_memory_t *memory;
    tensor_bpe_t *bpe;
} writer_t;

// Turn a text into tokens. Returns how many there are, or zero, after printing the
// reason, if it's empty or too long.
static uint32_t read_text(const writer_t *w, const char *text, uint32_t max, int32_t tokens[MAX_TOKENS])
{
    tensor_pool_zero(w->pool);
    tensor_t *t = tensor_bpe_encode(w->pool, w->bpe, text, strlen(text));
    uint32_t n = t ? tensor_nelems(t) : 0;
    if (n == 0 || n > max)
    {
        fprintf(stderr, "the text is empty, or longer than %u tokens\n", max);
        return 0;
    }
    memcpy(tokens, tensor_data_int32(t), n * sizeof(int32_t));
    return n;
}

///////////////////////////////////////////////////////////////////////////////
// CHOICES

static int largest_first(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x < y) - (x > y);
}

// Print how sure the network is of the next token, and how many top_p would keep
static bool show_choices(const writer_t *w, const char *text)
{
    int32_t tokens[MAX_TOKENS];
    uint32_t n = read_text(w, text, MAX_TOKENS, tokens), count = tensor_bpe_count(w->bpe);
    tensor_t *scores = n > 0 ? nn_forward(w->pool, w->net, tensor_create_int32(w->pool, (uint32_t[]){1, n, 0}, tokens)) : NULL;
    tensor_t *last = scores ? tensor_slice(w->pool, tensor_reshape(w->pool, scores, (uint32_t[]){n, count, 0}), n - 1, 1) : NULL;
    tensor_t *chances = last ? tensor_softmax(w->pool, last) : NULL;
    if (!tensor_run(chances))
    {
        return false;
    }
    const char *likeliest = tensor_bpe_token(w->bpe, tensor_data_int32(tensor_argmax(w->pool, chances))[0], NULL);
    float *chance = tensor_data(chances);
    qsort(chance, count, sizeof(float), largest_first);
    double top_k = 0, top_p = 0;
    uint32_t kept = 0;
    for (uint32_t i = 0; i < TOP_K; i++)
    {
        top_k += chance[i];
    }
    while (kept < count && top_p < TOP_P)
    {
        top_p += chance[kept++];
    }
    printf("  %-34s%-12s %3.0f%%  %12.0f%%  %12u\n", text, likeliest, 100 * chance[0], 100 * top_k, kept);
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// MEASURING

// How much of a text, after the first few tokens, has been said already: the part of
// its runs of tokens which are also somewhere before
static double repeats(const int32_t *tokens, uint32_t from, uint32_t n)
{
    uint32_t again = 0, total = 0;
    for (uint32_t i = from; i + RUN <= n; i++, total++)
    {
        bool found = false;
        for (uint32_t j = 0; !found && j < i; j++)
        {
            found = memcmp(tokens + i, tokens + j, RUN * sizeof(int32_t)) == 0;
        }
        again += found;
    }
    return total > 0 ? (double)again / total : 0;
}

// How unlikely the network finds each token after the first few, in bits. NAN on error.
static double surprise(const writer_t *w, const int32_t *tokens, uint32_t from, uint32_t n)
{
    tensor_pool_zero(w->pool);
    int32_t next[MAX_TOKENS];
    for (uint32_t i = 0; i + 1 < n; i++)
    {
        next[i] = i + 1 >= from ? tokens[i + 1] : TENSOR_IGNORE;
    }
    tensor_t *scores = nn_forward(w->pool, w->net, tensor_create_int32(w->pool, (uint32_t[]){1, n - 1, 0}, tokens));
    tensor_t *rows = scores ? tensor_reshape(w->pool, scores, (uint32_t[]){n - 1, tensor_dim(scores, 2), 0}) : NULL;
    tensor_t *loss = tensor_cross_entropy(w->pool, rows, tensor_create_int32(w->pool, (uint32_t[]){n - 1, 0}, next));
    return tensor_run(loss) ? tensor_item(loss) / log(2) : NAN;
}

typedef struct
{
    double repeats, surprise; // The mean for all the passages
    int passages, capitals;
} result_t;

// Carry on from the start of each passage, or with a NULL pick, read how it really went on
static bool measure_passages(const writer_t *w, const text_t *articles, int n, const tensor_pick_t *pick, result_t *result)
{
    for (int i = 0; i < n; i++)
    {
        for (uint32_t j = 0; j < PASSAGES && (j + 1) * (READ + WRITE) <= articles[i].size; j++)
        {
            int32_t tokens[READ + WRITE];
            uint32_t size = READ + WRITE;
            memcpy(tokens, articles[i].tokens + j * size, sizeof(tokens));
            tensor_pool_zero(w->pool);
            if (pick != NULL)
            {
                size = nn_generate(w->pool, w->net, w->memory, tokens, READ, size, tensor_bpe_end(w->bpe), pick);
            }
            if (size == 0)
            {
                return false;
            }

            // It can decide that the text ends here, and then there's nothing to measure
            if (size < READ + RUN)
            {
                continue;
            }
            result->repeats += repeats(tokens, READ, size);
            result->surprise += surprise(w, tokens, READ, size);
            result->passages++;
        }
    }
    result->repeats /= result->passages;
    result->surprise /= result->passages;
    return !isnan(result->surprise);
}

static bool measure_capitals(const writer_t *w, const countries_t *countries, const tensor_pick_t *pick, result_t *result)
{
    for (int i = 0; i < countries->n; i++)
    {
        char text[128];
        int32_t tokens[MAX_TOKENS];
        snprintf(text, sizeof(text), "The capital of %s is the city of", countries->all[i].name);
        uint32_t n = read_text(w, text, MAX_TOKENS - CAPITAL, tokens);
        uint32_t total = n > 0 ? nn_generate(w->pool, w->net, w->memory, tokens, n, n + CAPITAL, tensor_bpe_end(w->bpe), pick) : 0;
        const char *said = total > n ? tensor_bpe_decode(w->pool, w->bpe, tokens + n, total - n) : "";
        if (total == 0 || said == NULL)
        {
            return false;
        }
        const char *capital = countries->all[i].capital;
        result->capitals += strncmp(said + (said[0] == ' '), capital, strlen(capital)) == 0;
    }
    return true;
}

int main(int argc, char **argv)
{
    const char *prompt = "The best thing about the sea is";
    bool only = argc > 2 && strcmp(argv[1], "-p") == 0;
    if (only)
    {
        prompt = argv[2];
        argc -= 2;
        argv += 2;
    }
    if (argc < 4)
    {
        fprintf(stderr, "usage: sampling [-p <prompt>] <gpt2.f16.gguf> <countryInfo.txt> <article.xml> ...\n");
        return EXIT_FAILURE;
    }
    tensor_use_gpu(true);
    tensor_pool_t *params = tensor_pool_create((size_t)640 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)1024 * 1024 * 1024);
    tensor_pool_t *data = tensor_pool_create((size_t)16 * 1024 * 1024);
    if (params == NULL || step == NULL || data == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_pool_use_grad(params, false);
    writer_t w = {.pool = step};
    w.net = gpt2_load(params, tensor_math_rand_generator_create(params, 1), argv[1], &w.bpe);
    w.memory = w.net ? nn_memory_create(params, w.net) : NULL;
    if (w.memory == NULL)
    {
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < WAYS; i++)
    {
        int32_t tokens[MAX_TOKENS];
        uint32_t n = read_text(&w, prompt, MAX_TOKENS - SHOW, tokens);
        n = n > 0 ? nn_generate(step, w.net, w.memory, tokens, n, n + SHOW, tensor_bpe_end(w.bpe), &ways[i].pick) : 0;
        const char *text = n > 0 ? tensor_bpe_decode(step, w.bpe, tokens, n) : NULL;
        if (text == NULL)
        {
            return EXIT_FAILURE;
        }
        printf("[%s]\n%s\n\n", ways[i].name, text);
        fflush(stdout);
    }
    printf("(Written by GPT-2)\n");
    if (only)
    {
        return EXIT_SUCCESS;
    }

    const char *texts[] = {"A, B, C, D, E,", "The Golden Gate Bridge is in San", "Monday, Tuesday, Wednesday,", "She opened the door and", "For breakfast I had"};
    printf("\nChoices for the next token:\n\n  %-34s%-12s       top_k %d has  top_p %.1f keeps\n", "", "likeliest", TOP_K, TOP_P);
    for (size_t i = 0; i < sizeof(texts) / sizeof(texts[0]); i++)
    {
        if (!show_choices(&w, texts[i]))
        {
            return EXIT_FAILURE;
        }
    }

    static countries_t countries;
    const int narticles = argc - 3;
    text_t *articles = tensor_pool_alloc(data, (size_t)narticles * sizeof(text_t), NULL);
    bool ok = articles != NULL && countries_load(argv[2], &countries);
    for (int i = 0; ok && i < narticles; i++)
    {
        ok = text_create(data, &articles[i], 64 * 1024) && article_teach(&articles[i], w.bpe, argv[i + 3]);
    }
    result_t people = {0};
    if (!ok || !measure_passages(&w, articles, narticles, NULL, &people))
    {
        return EXIT_FAILURE;
    }
    printf("\nCarrying on from %d passages, and finishing a sentence about %d capitals:\n\n  %-28s repeats  surprise  capitals\n", people.passages, countries.n, "");
    for (size_t i = 0; i < WAYS; i++)
    {
        result_t result = {0};
        if (!measure_passages(&w, articles, narticles, &ways[i].pick, &result) || !measure_capitals(&w, &countries, &ways[i].pick, &result))
        {
            return EXIT_FAILURE;
        }
        printf("  %-28s %6.0f%%  %8.2f  %8d\n", ways[i].name, 100 * result.repeats, result.surprise, result.capitals);
        fflush(stdout);
    }
    printf("  %-28s %6.0f%%  %8.2f\n", "what people wrote", 100 * people.repeats, people.surprise);
    tensor_pool_destroy(data);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
