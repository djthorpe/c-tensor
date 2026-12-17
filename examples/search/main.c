// Find the paragraph which answers a question, by its words and by its meaning. Then ask
// the network from the instruct example, with and without that paragraph to read.

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <tensor/bpe.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../gpt2/gpt2.h"
#include "../instruct/instruct.h"
#include "search.h"
#include "squad.h"

#define ANSWER 40    // Most tokens in an answer
#define ASK_EVERY 11 // Ask the network one in this many of the questions

static const char *ways[] = {"by words", "by meaning", "by both"};

// Whether one of the right answers is in what it said, as whole words
static bool is_right(const char *said, const question_t *q)
{
    for (uint32_t i = 0; i < q->nanswers; i++)
    {
        const size_t size = strlen(q->answers[i]);
        for (const char *at = said; size > 0 && (at = strcasestr(at, q->answers[i])) != NULL; at++)
        {
            if ((at == said || !isalnum((unsigned char)at[-1])) && !isalnum((unsigned char)at[size]))
            {
                return true;
            }
        }
    }
    return false;
}

// Search for a question, and show what was found and what the network says
static bool show(search_t *search, tensor_pool_t *step, nn_t *net, asked_t *asked, const char *question)
{
    tensor_pool_zero(step);
    tensor_t *row = meaning_create(step, net, asked->bpe, &question, 1, false);
    if (!tensor_run(row) || !search_run(search, question, tensor_data(row)))
    {
        return false;
    }
    printf("%s\n\n", question);
    uint32_t best[3];
    for (int way = 0; way < 3; way++)
    {
        best[way] = search_best(search, (way_t)way);
        const char *text = search->squad->paragraphs[best[way]].text;
        bool same = way > 0 && (best[way] == best[0] || best[way] == best[way - 1]);
        printf("[found %s]\n%s\n\n", ways[way], !same ? text : best[way] == best[0] ? "(the same as by words)" : "(the same as by meaning)");
    }
    for (int i = 0; i < 2; i++)
    {
        bool ended;
        asked->read = i == 0 ? NULL : search->squad->paragraphs[best[BY_BOTH]].text;
        const char *answer = instruct_answer(asked, question, ANSWER, &ended);
        if (answer == NULL)
        {
            return false;
        }
        printf("[%s]\n%s%s\n\n", i == 0 ? "answer from memory" : "answer after reading what was found by both", answer, ended ? "" : " ...");
        fflush(stdout);
    }
    return true;
}

// How often each way finds the right paragraph, and how often the network is right
static bool measure(search_t *search, asked_t *asked)
{
    const squad_t *squad = search->squad;
    const char *splits[SPLITS] = {"all of them", "none", "up to a third", "up to two thirds", "more"};
    found_t found[SPLITS];
    if (!search_test(search, found))
    {
        return false;
    }
    printf("How often the right one of %u paragraphs is first, by how many of the question's rare words are in it:\n\n  %-18s questions", squad->nparagraphs, "");
    for (int way = 0; way < 3; way++)
    {
        printf("  %10s", ways[way]);
    }
    for (int i = 0; i < SPLITS; i++)
    {
        printf("\n  %-18s %9u", splits[i], found[i].n);
        for (int way = 0; way < 3; way++)
        {
            printf("  %9.0f%%", 100.0 * found[i].first[way] / found[i].n);
        }
    }
    printf("\n  %-18s %9u", "in the best five", found[0].n);
    for (int way = 0; way < 3; way++)
    {
        printf("  %9.0f%%", 100.0 * found[0].five[way] / found[0].n);
    }

    printf("\n\nHow often the network's answer is right, with one in %d of the questions:\n\n", ASK_EVERY);
    fflush(stdout);
    const char *reads[] = {"nothing to read", "found by words", "found by meaning", "found by both", "the right paragraph"};
    uint32_t right[5] = {0}, n = 0;
    for (uint32_t q = 0; q < squad->nquestions; q += ASK_EVERY, n++)
    {
        const question_t *question = &squad->questions[q];
        if (!search_run(search, question->text, tensor_data(search->questions) + (size_t)q * tensor_dim(search->questions, 1)))
        {
            return false;
        }
        for (int i = 0; i < 5; i++)
        {
            bool ended;
            const uint32_t p = i >= 1 && i <= 3 ? search_best(search, (way_t)(i - 1)) : question->paragraph;
            asked->read = i == 0 ? NULL : squad->paragraphs[p].text;
            const char *answer = instruct_answer(asked, question->text, ANSWER, &ended);
            if (answer == NULL)
            {
                return false;
            }
            right[i] += is_right(answer, question);
        }
    }
    for (int i = 0; i < 5; i++)
    {
        printf("  %-20s %3u of %u (%.0f%%)\n", reads[i], right[i], n, 100.0 * right[i] / n);
    }
    return true;
}

int main(int argc, char **argv)
{
    const char *program = argv[0];
    bool test = argc > 1 && strcmp(argv[1], "-t") == 0;
    argc -= test;
    argv += test;
    if (argc < 5)
    {
        fprintf(stderr, "usage: %s [-t] <gpt2.f16.gguf> <trained to search> <trained to answer> <dev-v1.1.json> [question ...]\n", program);
        return EXIT_FAILURE;
    }
    tensor_use_gpu(true);
    tensor_pool_t *params = tensor_pool_create((size_t)1200 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)2 * 1024 * 1024 * 1024);
    tensor_pool_t *answers = tensor_pool_create((size_t)1024 * 1024 * 1024);
    tensor_pool_t *data = tensor_pool_create((size_t)128 * 1024 * 1024);
    tensor_math_rand_generator_t *rng = params ? tensor_math_rand_generator_create(params, 1) : NULL;
    if (rng == NULL || step == NULL || answers == NULL || data == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_pool_use_grad(params, false);
    tensor_pool_lazy(step, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);
    static squad_t squad;
    search_t search;
    asked_t asked = {.pool = answers};
    nn_t *net = gpt2_load_rows(params, rng, argv[1], &asked.bpe);
    if (net == NULL || !nn_lora_load(net, argv[2]) || !squad_load(data, argv[4], &squad))
    {
        return EXIT_FAILURE;
    }
    asked.net = nn_load(params, rng, argv[3]);
    asked.memory = asked.net ? nn_memory_create(params, asked.net) : NULL;
    if (asked.memory == NULL || !search_create(data, step, net, asked.bpe, &squad, &search))
    {
        return EXIT_FAILURE;
    }
    if (test)
    {
        return search_questions(data, step, net, asked.bpe, &search) && measure(&search, &asked) ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    const char *examples[] = {
        "How many turnovers did Cam Newton have?",
        "How do teachers get paid?",
        "Did the inventor ever get married?",
    };
    const char **questions = argc > 5 ? (const char **)argv + 5 : examples;
    const int n = argc > 5 ? argc - 5 : (int)(sizeof(examples) / sizeof(examples[0]));
    for (int i = 0; i < n; i++)
    {
        printf("%s", i > 0 ? "--------\n\n" : "");
        if (!show(&search, step, net, &asked, questions[i]))
        {
            return EXIT_FAILURE;
        }
    }
    printf("(The answers are written by GPT-2, after more training)\n");
    tensor_pool_destroy(data);
    tensor_pool_destroy(answers);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
