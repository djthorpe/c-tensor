// Ask the network from train.c some questions, and run the tools which it asks for

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "tools.h"

#define EACH 40 // Questions of each kind

static bool show(const tools_t *tools, const char *question)
{
    reply_t r;
    if (!tools_answer(tools, question, &r))
    {
        return false;
    }
    printf("%s\n", question);
    if (r.calls > 0)
    {
        printf("    asks for   %s\n    gets       %s\n", r.call, r.result);
    }
    printf("    answers    %s%s\n\n", r.answer, r.calls > 1 ? " (after more calls)" : "");
    fflush(stdout);
    return true;
}

// Whether a text has these words in it, and not as part of longer ones
static bool has(const char *text, const char *words)
{
    const size_t size = strlen(words);
    for (const char *at = text; (at = strstr(at, words)) != NULL; at++)
    {
        if ((at == text || !isalnum((unsigned char)at[-1])) && !isalnum((unsigned char)at[size]))
        {
            return true;
        }
    }
    return false;
}

// Whether this is the last number in a text. The ones before it may only repeat the
// question, as in "3 * 1 is 4."
static bool last_number(const char *text, const char *want)
{
    char number[RESULT] = "";
    for (const char *at = text; *at != 0;)
    {
        if (!isdigit((unsigned char)*at))
        {
            at++;
            continue;
        }
        size_t n = 0;
        if (at > text && at[-1] == '-' && (at - 1 == text || !isalnum((unsigned char)at[-2])))
        {
            number[n++] = '-';
        }
        // A point or a comma is part of it when there's a digit after it
        for (; isdigit((unsigned char)*at) || ((*at == '.' || *at == ',') && isdigit((unsigned char)at[1])); at++)
        {
            if (*at != ',' && n + 1 < sizeof(number))
            {
                number[n++] = *at;
            }
        }
        number[n] = 0;
    }
    return strcmp(number, want) == 0;
}

typedef struct
{
    int n, called, tool, call, right, unread;
} score_t;

static bool mark(const tools_t *tools, const example_t *e, score_t *s, bool print)
{
    reply_t r;
    if (!tools_answer(tools, e->question, &r))
    {
        return false;
    }
    const size_t name = strcspn(e->call, ":");
    const bool call = strcmp(r.call, e->call) == 0;

    // An answer is right if it has the result in it, which for a sum has to be the last
    // number. If the result is that there's none, it has to say so.
    const char *want = strcmp(e->result, "unknown") == 0 ? "don't know" : e->result;
    const bool sum = e->kind == KIND_SUM || e->kind == KIND_STORY;
    const bool right = e->call[0] == 0 ? r.calls == 0 : sum ? last_number(r.answer, want) : has(r.answer, want);
    s->n++;
    s->called += r.calls > 0;
    s->tool += r.calls > 0 && strncmp(r.call, e->call, name + 1) == 0;
    s->call += call;
    s->right += right;
    s->unread += r.unread;
    if (print && !right)
    {
        printf("      %s [%s] %s -> %s\n", e->question, r.call, r.result, r.answer);
    }
    return true;
}

static bool test(const tools_t *tools, const dolly_list_t *list, bool print)
{
    static const struct
    {
        const char *name;
        kind_t kind;
        int digits;
    } rows[] = {
        {"capitals", KIND_CAPITAL, 0}, {"people", KIND_PEOPLE, 0}, {"places which don't exist", KIND_UNKNOWN, 0}, {"sums, 1 digit", KIND_SUM, 1}, {"sums, 2 digits", KIND_SUM, 2}, {"sums, 3 digits", KIND_SUM, 3}, {"sums, 4 digits", KIND_SUM, 4}, {"sums, 5 digits", KIND_SUM, 5}, {"sums, 6 digits", KIND_SUM, 6}, {"sums in a story", KIND_STORY, 2}, {"Dolly", KIND_NONE, 0}, {"close, but no tool fits", KIND_NONE, 1},
    };
    static const char *const close[] = {
        "What language do people speak in France?", "What is the best thing to eat in Japan?", "Which countries are next to Germany?", "Who is the president of Kenya?", "What colour is the flag of Italy?", "Is Canada larger than Mexico?", "What is the weather like in Norway?", "Why do people like Paris?",
        "What is a prime number?", "How many legs does a spider have?", "How many days are there in a week?", "What is a capital letter?", "Who invented the calculator?", "What year did the second world war end?", "How do I learn to count?", "What is a population?",
    };
    printf("%-26s %5s %9s %9s %9s %9s %9s\n", "", "asked", "called", "tool", "call", "right", "unread");
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++)
    {
        tensor_pool_t *pool = tensor_pool_create(4096);
        tensor_math_rand_generator_t *rng = pool ? tensor_math_rand_generator_create(pool, 100 + i) : NULL;
        score_t s = {0};
        const size_t n = rows[i].kind != KIND_NONE ? EACH : rows[i].digits ? sizeof(close) / sizeof(close[0]) : list->ntest;
        for (size_t j = 0; rng != NULL && j < n && s.n < 60; j++)
        {
            example_t e = {.kind = KIND_NONE};
            if (rows[i].kind != KIND_NONE)
            {
                example_create(rng, tools->countries, rows[i].kind, true, rows[i].digits, 0, &e);
            }
            else
            {
                const char *question = rows[i].digits ? close[j] : list->test[j].question;
                if (strlen(question) >= sizeof(e.question))
                {
                    continue;
                }
                strcpy(e.question, question);
            }
            if (!mark(tools, &e, &s, print))
            {
                return false;
            }
        }
        tensor_pool_destroy(pool);
        printf("%-26s %5d %9d %9d %9d %9d %9d\n", rows[i].name, s.n, s.called, s.tool, s.call, s.right, s.unread);
        fflush(stdout);
    }
    return true;
}

int main(int argc, char **argv)
{
    const char *program = argv[0];
    bool testing = false, rules = true, print = false;
    while (argc > 1 && argv[1][0] == '-')
    {
        testing = testing || argv[1][1] == 't';
        rules = rules && argv[1][1] != 'n';
        print = print || argv[1][1] == 'v';
        argc--;
        argv++;
    }
    if (argc < 5)
    {
        fprintf(stderr, "usage: %s [-t] [-n] <gpt2.f16.gguf> <trained network> <databricks-dolly-15k.jsonl> <countryInfo.txt> [question ...]\n", program);
        return EXIT_FAILURE;
    }
    tensor_use_gpu(true);
    tensor_pool_t *data = tensor_pool_create((size_t)512 * 1024 * 1024);
    tensor_pool_t *params = tensor_pool_create((size_t)1024 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)1024 * 1024 * 1024);
    tensor_math_rand_generator_t *rng = data ? tensor_math_rand_generator_create(data, 1) : NULL;
    static countries_t countries;
    dolly_list_t list;
    tools_t tools = {.asked = {.pool = step}, .countries = &countries};
    tensor_gguf_t *file = rng && params && step ? tensor_gguf_read(params, argv[1]) : NULL;
    tools.asked.bpe = file ? tensor_bpe_from_gguf(data, file) : NULL;
    if (tools.asked.bpe == NULL || !dolly_load(data, argv[3], &list) || !countries_load(argv[4], &countries))
    {
        return EXIT_FAILURE;
    }
    tensor_pool_use_grad(params, false);
    tools.asked.net = nn_load(params, rng, argv[2]);
    tools.asked.memory = tools.asked.net ? nn_memory_create(params, tools.asked.net) : NULL;
    tools.grammar = rules ? tensor_grammar_create(data, tools.asked.bpe, tensor_bpe_end(tools.asked.bpe), tools_rules) : NULL;
    if (tools.asked.memory == NULL || (rules && tools.grammar == NULL))
    {
        return EXIT_FAILURE;
    }
    if (testing)
    {
        return test(&tools, &list, print) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    static const char *const examples[] = {
        "What is 23 * 17?", "What is the capital of Australia?", "How many people live in Nigeria?", "What is the capital of Wakanda?", "What do dogs like to do?",
    };
    for (int i = 0; i < (argc > 5 ? argc - 5 : (int)(sizeof(examples) / sizeof(examples[0]))); i++)
    {
        if (!show(&tools, argc > 5 ? argv[5 + i] : examples[i]))
        {
            return EXIT_FAILURE;
        }
    }
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);
    return EXIT_SUCCESS;
}
