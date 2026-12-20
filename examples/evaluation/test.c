#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include <tensor/grammar.h>
#include <tensor/math.h>
#include "../tools/tools.h"
#include "evaluation.h"

#define ANSWER 60       // Most tokens in an answer, as in the grammar example
#define ANSWER_READ 40  // ... after reading a paragraph, as in the search example
#define ANSWER_LONG 150 // ... in JSON, or for a sum, which it may work out in steps
#define ASK_EVERY 11    // Ask one in this many of the questions about paragraphs
#define SUMS 40         // Of each length

static const char *const continents[][2] = {{"AF", "Africa"}, {"AS", "Asia"}, {"EU", "Europe"}, {"NA", "North America"}, {"SA", "South America"}, {"OC", "Oceania"}};
#define CONTINENTS (sizeof(continents) / sizeof(continents[0]))

const char *model_ask(model_t *model, tensor_pool_t *work, const char *question, const char *rules, uint32_t max, bool *ended)
{
    tensor_pick_t pick;
    model->asked.pick = NULL;
    if (rules != NULL)
    {
        tensor_pool_zero(work);
        char all[4096];
        const int size = snprintf(all, sizeof(all), "root ::= \"%s\" answer\n%s", model->before, rules);
        tensor_grammar_t *grammar = size < (int)sizeof(all) ? tensor_grammar_create(work, model->asked.bpe, tensor_bpe_end(model->asked.bpe), all) : NULL;
        if (grammar == NULL)
        {
            return NULL;
        }
        pick = tensor_grammar_pick(grammar, (tensor_pick_t){0});
        model->asked.pick = &pick;
    }
    const char *answer = model->answer(&model->asked, question, max, ended);
    model->asked.pick = NULL;
    return answer;
}

///////////////////////////////////////////////////////////////////////////////
// MARKING

// Any JSON object, with spaces and new lines wherever they're allowed
static const char *const json_rules =
    "root   ::= object\n"
    "s      ::= [ \\n\\r\\t]*\n"
    "value  ::= object | array | text | number | \"true\" | \"false\" | \"null\"\n"
    "object ::= \"{\" s (pair (s \",\" s pair)*)? s \"}\"\n"
    "pair   ::= text s \":\" s value\n"
    "array  ::= \"[\" s (value (s \",\" s value)*)? s \"]\"\n"
    "text   ::= \"\\\"\" ([^\"\\\\\\x01-\\x1f] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4}))* \"\\\"\"\n"
    "number ::= \"-\"? (\"0\" | [1-9] [0-9]*) (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)?\n";

// Whether there's JSON in an answer, from its first { to its last }
static bool has_json(tensor_pool_t *work, tensor_bpe_t *bpe, const char *answer)
{
    const char *from = strchr(answer, '{'), *to = strrchr(answer, '}');
    if (from == NULL || to == NULL || to < from)
    {
        return false;
    }
    tensor_pool_zero(work);
    tensor_grammar_t *grammar = tensor_grammar_create(work, bpe, -1, json_rules);
    tensor_t *t = tensor_bpe_encode(work, bpe, from, (size_t)(to - from) + 1);
    bool ok = grammar != NULL && t != NULL;
    for (uint32_t i = 0; ok && i < tensor_nelems(t); i++)
    {
        ok = tensor_grammar_accept(grammar, tensor_data_int32(t)[i]);
    }
    return ok && tensor_grammar_can_end(grammar);
}

///////////////////////////////////////////////////////////////////////////////
// QUESTIONS

typedef struct
{
    model_t *model;
    tensor_pool_t *work;
    const countries_t *countries;
    const squad_t *squad;
    bool print;
} test_t;

static const char *ask(const test_t *t, const char *question, const char *rules, uint32_t max)
{
    bool ended;
    const char *answer = model_ask(t->model, t->work, question, rules, max, &ended);
    if (t->print && answer != NULL)
    {
        printf("[%s] %s\n    %s%s\n", t->model->name, question, answer, ended ? "" : " ...");
    }
    return answer;
}

// Each test returns how many are right, or -1 on error

static int test_capitals(const test_t *t, int json)
{
    int right = 0;
    for (int i = 0; i < t->countries->n; i++)
    {
        const country_t *country = &t->countries->all[i];
        char question[256];
        snprintf(question, sizeof(question), json ? "Write JSON with the country, capital and continent of %s." : "What is the capital of %s?", country->name);
        const char *answer = ask(t, question, NULL, json ? ANSWER_LONG : ANSWER);
        if (answer == NULL)
        {
            return -1;
        }
        right += json ? has_json(t->work, t->model->asked.bpe, answer) : instruct_has_capital(answer, country);
    }
    return right;
}

static int test_yes(const test_t *t, int wrong)
{
    int right = 0;
    const countries_t *c = t->countries;
    for (int i = 0; i < c->n; i++)
    {
        char question[256];
        snprintf(question, sizeof(question), "Is %s the capital of %s?", c->all[(i + wrong * c->n / 4) % c->n].capital, c->all[i].name);
        const char *answer = ask(t, question, "answer ::= (\"Yes\" | \"No\") \".\"", ANSWER);
        if (answer == NULL)
        {
            return -1;
        }
        right += answer[0] == (wrong ? 'N' : 'Y');
    }
    return right;
}

// With how set to 1, the answer has to be just the continent, and with 2 it has to be in
// a sentence
static int test_continents(const test_t *t, int how)
{
    static const char *const list = "(\"Africa\" | \"Asia\" | \"Europe\" | \"North America\" | \"South America\" | \"Oceania\")";
    int right = 0;
    for (int i = 0; i < t->countries->n; i++)
    {
        const country_t *country = &t->countries->all[i];
        char question[256], rules[512];
        snprintf(question, sizeof(question), "Which continent is %s in?", country->name);
        if (how == 1)
        {
            snprintf(rules, sizeof(rules), "answer ::= %s", list);
        }
        else
        {
            // Some names start with "the"
            snprintf(rules, sizeof(rules), "answer ::= \"%c%s is in \" %s \".\"", toupper((unsigned char)country->name[0]), country->name + 1, list);
        }
        const char *answer = ask(t, question, how ? rules : NULL, ANSWER);
        if (answer == NULL)
        {
            return -1;
        }
        for (size_t c = 0; c < CONTINENTS; c++)
        {
            right += strcmp(country->continent, continents[c][0]) == 0 && instruct_has_continent(answer, country, continents[c][1]);
        }
    }
    return right;
}

static int test_squad(const test_t *t, int read)
{
    int right = 0;
    for (uint32_t q = 0; q < t->squad->nquestions; q += ASK_EVERY)
    {
        const question_t *question = &t->squad->questions[q];
        t->model->asked.read = read ? t->squad->paragraphs[question->paragraph].text : NULL;
        const char *answer = ask(t, question->text, NULL, ANSWER_READ);
        t->model->asked.read = NULL;
        if (answer == NULL)
        {
            return -1;
        }
        right += squad_right(answer, question);
    }
    return right;
}

static int test_sums(const test_t *t, int digits)
{
    tensor_pool_t *pool = tensor_pool_create(4096);
    tensor_math_rand_generator_t *rng = pool ? tensor_math_rand_generator_create(pool, (uint64_t)(102 + digits)) : NULL;
    int right = rng ? 0 : -1;
    for (int i = 0; i < SUMS && right >= 0; i++)
    {
        example_t e;
        example_create(rng, t->countries, KIND_SUM, true, digits, 0, &e);
        const char *answer = ask(t, e.question, NULL, ANSWER_LONG);
        right = answer ? right + tools_last_number(answer, e.result) : -1;
    }
    tensor_pool_destroy(pool);
    return right;
}

bool evaluation_test(model_t models[MODELS], tensor_pool_t *work, const countries_t *countries, const squad_t *squad, bool print)
{
    const int questions = (int)((squad->nquestions + ASK_EVERY - 1) / ASK_EVERY);
    const struct
    {
        const char *name;
        int (*test)(const test_t *t, int how);
        int how, n;
    } rows[] = {
        {"the capital of a country", test_capitals, 0, countries->n},
        {"its continent", test_continents, 0, countries->n},
        {"... as one word, with a grammar", test_continents, 1, countries->n},
        {"... in a sentence, with a grammar", test_continents, 2, countries->n},
        {"yes, that's the capital", test_yes, 0, countries->n},
        {"no, that isn't the capital", test_yes, 1, countries->n},
        {"JSON, without a grammar", test_capitals, 1, countries->n},
        {"a question with nothing to read", test_squad, 0, questions},
        {"... with a paragraph to read", test_squad, 1, questions},
        {"a sum with 1 digit", test_sums, 1, SUMS},
        {"... with 2 digits", test_sums, 2, SUMS},
        {"... with 3 digits", test_sums, 3, SUMS},
    };
    printf("%-34s %6s", "", "asked");
    for (int m = 0; m < MODELS; m++)
    {
        printf("  %12s", models[m].name);
    }
    printf("\n");
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++)
    {
        int right[MODELS];
        for (int m = 0; m < MODELS; m++)
        {
            const test_t t = {.model = &models[m], .work = work, .countries = countries, .squad = squad, .print = print};
            right[m] = rows[i].test(&t, rows[i].how);
            if (right[m] < 0)
            {
                return false;
            }
        }
        printf("%-34s %6d", rows[i].name, rows[i].n);
        for (int m = 0; m < MODELS; m++)
        {
            printf("  %6d (%2.0f%%)", right[m], 100.0 * right[m] / rows[i].n);
        }
        printf("\n");
        fflush(stdout);
    }
    return true;
}
