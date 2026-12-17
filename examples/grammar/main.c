// Ask the network from the instruct example some questions, with and without rules for
// how the answer has to be written

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>
#include <tensor/grammar.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../finetune/facts.h"
#include "../instruct/instruct.h"

#define ANSWER 60 // Most tokens in an answer
#define RULES 16384

static const char *const continents[][2] = {{"AF", "Africa"}, {"AS", "Asia"}, {"EU", "Europe"}, {"NA", "North America"}, {"SA", "South America"}, {"OC", "Oceania"}};
#define CONTINENTS (sizeof(continents) / sizeof(continents[0]))

// Ask a question. With rules, the answer has to fit them. The grammar is only needed for
// this, so the pool for it is zeroed first.
static const char *ask(asked_t *asked, tensor_pool_t *work, const char *question, const char *rules, bool *ended)
{
    tensor_pick_t pick;
    asked->pick = NULL;
    if (rules != NULL)
    {
        tensor_pool_zero(work);
        tensor_grammar_t *grammar = tensor_grammar_create(work, asked->bpe, tensor_bpe_end(asked->bpe), rules);
        if (grammar == NULL)
        {
            return NULL;
        }
        pick = tensor_grammar_pick(grammar, (tensor_pick_t){0});
        asked->pick = &pick;
    }
    const char *answer = instruct_answer(asked, question, ANSWER, ended);
    asked->pick = NULL;
    return answer;
}

static bool read_rules(const char *path, char rules[RULES])
{
    FILE *f = fopen(path, "r");
    size_t n = f ? fread(rules, 1, RULES, f) : RULES;
    if (f != NULL)
    {
        fclose(f);
    }
    if (n == RULES)
    {
        fprintf(stderr, "can't read %s, or it's too long\n", path);
        return false;
    }
    rules[n] = 0;
    return true;
}

static bool show(asked_t *asked, tensor_pool_t *work, const char *question, const char *path)
{
    static char rules[RULES];
    if (!read_rules(path, rules))
    {
        return false;
    }
    printf("%s\n\n", question);
    for (int i = 0; i < 2; i++)
    {
        bool ended;
        const char *answer = ask(asked, work, question, i == 0 ? NULL : rules, &ended);
        if (answer == NULL)
        {
            return false;
        }
        printf("[%s]\n%s%s\n\n", i == 0 ? "no rules" : path, answer, ended ? "" : " ...");
        fflush(stdout);
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// MEASURING

// Ways to write the answer to "What is the capital of France?", with the name of the
// country for %s
static const struct
{
    const char *name, *rules;
} forms[] = {
    {"Paris.", "root ::= \" \" capital \".\""},
    {"The capital of France is Paris.", "root ::= \" The capital of %s is \" capital \".\""},
    {"The capital of France is the city of Paris.", "root ::= \" The capital of %s is the city of \" capital \".\""},
    {"{\"country\": \"France\", \"capital\": \"Paris\"}", "root ::= \" {\\\"country\\\": \\\"%s\\\", \\\"capital\\\": \\\"\" capital \"\\\"}\""},
};
#define FORMS (sizeof(forms) / sizeof(forms[0]))

// How many capitals it gets right, for each way to write them: when it can be any name, and
// when it has to be one out of a list of all of them
static bool test_capitals(asked_t *asked, tensor_pool_t *work, const countries_t *countries)
{
    static char list[RULES / 2], rules[RULES];
    size_t size = 0;
    for (int i = 0; i < countries->n; i++)
    {
        size += (size_t)snprintf(list + size, sizeof(list) - size, "%s\"%s\"", i > 0 ? " | " : "", countries->all[i].capital);
        if (size >= sizeof(list))
        {
            return false;
        }
    }
    const char *capitals[] = {"[A-Z] [^.\"\\\\\\x01-\\x1f]{0,30}", list};
    int right[FORMS][2] = {{0}}, without = 0;
    for (int i = 0; i < countries->n; i++)
    {
        const country_t *country = &countries->all[i];
        char question[256], form[512];
        bool ended;
        snprintf(question, sizeof(question), "What is the capital of %s?", country->name);
        const char *answer = ask(asked, work, question, NULL, &ended);
        if (answer == NULL)
        {
            return false;
        }
        without += instruct_has_capital(answer, country);
        for (size_t f = 0; f < FORMS; f++)
        {
            snprintf(form, sizeof(form), forms[f].rules, country->name);
            for (int c = 0; c < 2; c++)
            {
                snprintf(rules, sizeof(rules), "%s\ncapital ::= %s\n", form, capitals[c]);
                answer = ask(asked, work, question, rules, &ended);
                if (answer == NULL)
                {
                    return false;
                }
                right[f][c] += instruct_has_capital(answer, country);
            }
        }
    }
    printf("Capitals, of %d:\n\n  %-46s any name  from a list\n  %-46s %8d\n", countries->n, "", "no rules", without);
    for (size_t f = 0; f < FORMS; f++)
    {
        printf("  %-46s %8d  %11d\n", forms[f].name, right[f][0], right[f][1]);
    }
    printf("\n");
    fflush(stdout);
    return true;
}

// How often it says yes, when that's right and when it isn't
static bool test_yes(asked_t *asked, tensor_pool_t *work, const countries_t *countries)
{
    int yes[2] = {0};
    for (int i = 0; i < countries->n; i++)
    {
        for (int wrong = 0; wrong < 2; wrong++)
        {
            char question[256];
            bool ended;
            const country_t *other = &countries->all[(i + wrong * countries->n / 4) % countries->n];
            snprintf(question, sizeof(question), "Is %s the capital of %s?", other->capital, countries->all[i].name);
            const char *answer = ask(asked, work, question, "root ::= \" \" (\"Yes\" | \"No\") \".\"", &ended);
            if (answer == NULL)
            {
                return false;
            }
            yes[wrong] += answer[0] == 'Y';
        }
    }
    printf("Is ... the capital of ...?\n\n  when it is, it says yes to     %d of %d\n  when it isn't, it says yes to  %d of %d\n\n", yes[0], countries->n, yes[1], countries->n);
    fflush(stdout);
    return true;
}

// How likely the network finds a whole answer. NAN on error.
static double log_chance(asked_t *asked, const char *question, const char *answer)
{
    tensor_pool_zero(asked->pool);
    char text[512];
    const int start = snprintf(text, sizeof(text), "Question: %s\nAnswer:", question), size = start + snprintf(text + start, sizeof(text) - (size_t)start, " %s", answer);
    tensor_t *before = tensor_bpe_encode(asked->pool, asked->bpe, text, (size_t)start), *x = tensor_bpe_encode(asked->pool, asked->bpe, text, (size_t)size);
    const uint32_t n = x ? tensor_nelems(x) : 0;
    tensor_t *y = n > 0 ? tensor_create_int32(asked->pool, (uint32_t[]){n, 0}, NULL) : NULL;
    if (before == NULL || y == NULL)
    {
        return NAN;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        const int32_t next = i + 1 < n ? tensor_data_int32(x)[i + 1] : tensor_bpe_end(asked->bpe);
        tensor_data_int32(y)[i] = i + 1 < tensor_nelems(before) ? TENSOR_IGNORE : next;
    }
    tensor_t *scores = nn_forward(asked->pool, asked->net, tensor_reshape(asked->pool, x, (uint32_t[]){1, n, 0}));
    tensor_t *chance = scores ? tensor_log_chance(asked->pool, tensor_reshape(asked->pool, scores, (uint32_t[]){n, tensor_dim(scores, 2), 0}), y) : NULL;
    return tensor_run(chance) ? tensor_item(chance) : NAN;
}

static bool test_continents(asked_t *asked, tensor_pool_t *work, const countries_t *countries)
{
    int named = 0, right[3] = {0}, said[CONTINENTS] = {0}, real[CONTINENTS] = {0};
    for (int i = 0; i < countries->n; i++)
    {
        char question[256];
        bool ended;
        snprintf(question, sizeof(question), "Which continent is %s in?", countries->all[i].name);
        const char *answer = ask(asked, work, question, NULL, &ended);
        if (answer == NULL)
        {
            return false;
        }
        bool any = false;
        for (size_t c = 0; c < CONTINENTS; c++)
        {
            const bool is = strcmp(countries->all[i].continent, continents[c][0]) == 0, has = instruct_has_continent(answer, &countries->all[i], continents[c][1]);
            real[c] += is;
            any = any || has;
            right[0] += is && has;
        }
        named += any;
        answer = ask(asked, work, question,
                     "root ::= \" \" (\"Africa\" | \"Asia\" | \"Europe\" | \"North America\" | \"South America\" | \"Oceania\")", &ended);
        if (answer == NULL)
        {
            return false;
        }
        for (size_t c = 0; c < CONTINENTS; c++)
        {
            const bool has = strcmp(answer, continents[c][1]) == 0;
            said[c] += has;
            right[1] += has && strcmp(countries->all[i].continent, continents[c][0]) == 0;
        }

        // Compare the whole answers, in place of picking a token at a time
        size_t best = 0;
        double most = -INFINITY;
        for (size_t c = 0; c < CONTINENTS; c++)
        {
            const double chance = log_chance(asked, question, continents[c][1]);
            if (isnan(chance))
            {
                return false;
            }
            best = chance > most ? c : best;
            most = chance > most ? chance : most;
        }
        right[2] += strcmp(countries->all[i].continent, continents[best][0]) == 0;
    }
    printf("Continents, of %d:\n\n", countries->n);
    printf("  no rules                      names one for %d, and %d are right\n", named, right[0]);
    printf("  with a grammar                %d are right\n", right[1]);
    printf("  the likeliest whole answer    %d are right\n\n", right[2]);
    for (size_t c = 0; c < CONTINENTS; c++)
    {
        printf("  %-16s has %2d, and with a grammar it says this for %d\n", continents[c][1], real[c], said[c]);
    }
    return true;
}

int main(int argc, char **argv)
{
    // With -t, measure. With -r, use these rules for the questions.
    const char *program = argv[0], *rules = NULL;
    const bool test = argc > 1 && strcmp(argv[1], "-t") == 0;
    argc -= test;
    argv += test;
    if (argc > 2 && strcmp(argv[1], "-r") == 0)
    {
        rules = argv[2];
        argc -= 2;
        argv += 2;
    }
    if (argc < 4 || (argc > 4) != (rules != NULL))
    {
        fprintf(stderr, "usage: %s [-t] <gpt2.f16.gguf> <trained network> <countryInfo.txt>\n       %s -r <rules.gbnf> <gpt2.f16.gguf> <trained network> <countryInfo.txt> <question> ...\n", program, program);
        return EXIT_FAILURE;
    }
    tensor_use_gpu(true);
    tensor_pool_t *params = tensor_pool_create((size_t)640 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)1024 * 1024 * 1024);
    tensor_pool_t *work = tensor_pool_create((size_t)400 * 1024 * 1024);
    tensor_math_rand_generator_t *rng = params ? tensor_math_rand_generator_create(params, 1) : NULL;
    if (rng == NULL || step == NULL || work == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    // Only the tokenizer is needed from GPT-2's own file
    tensor_pool_use_grad(params, false);
    static countries_t countries;
    tensor_gguf_t *file = tensor_gguf_read(work, argv[1]);
    asked_t asked = {.pool = step, .bpe = file ? tensor_bpe_from_gguf(params, file) : NULL};
    asked.net = asked.bpe ? nn_load(params, rng, argv[2]) : NULL;
    asked.memory = asked.net ? nn_memory_create(params, asked.net) : NULL;
    if (asked.memory == NULL || !countries_load(argv[3], &countries))
    {
        return EXIT_FAILURE;
    }
    if (test)
    {
        return test_capitals(&asked, work, &countries) && test_yes(&asked, work, &countries) && test_continents(&asked, work, &countries) ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    const char *examples[][2] = {
        {"Is the moon a planet?", "examples/grammar/yes_no.gbnf"},
        {"Which continent is Argentina in?", "examples/grammar/continent.gbnf"},
        {"Which continent is Bangladesh in?", "examples/grammar/continent.gbnf"},
        {"Write JSON with the country, capital and continent of Japan.", "examples/grammar/country.gbnf"},
        {"Write JSON about France.", "examples/grammar/country.gbnf"},
        {"Describe a cat in JSON, with its name, age and colour.", "examples/grammar/json.gbnf"},
    };
    const int n = rules ? argc - 4 : (int)(sizeof(examples) / sizeof(examples[0]));
    for (int i = 0; i < n; i++)
    {
        printf("%s", i > 0 ? "--------\n\n" : "");
        if (!show(&asked, work, rules ? argv[4 + i] : examples[i][0], rules ? rules : examples[i][1]))
        {
            return EXIT_FAILURE;
        }
    }
    printf("(Written by GPT-2, after more training)\n");
    tensor_pool_destroy(work);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
