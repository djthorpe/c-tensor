#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "facts.h"

#define MIN_PEOPLE 1000000 // Leave out countries with fewer
#define ANSWER 8           // Tokens to write for an answer
#define UNSURE "I don't know"
#define QUESTION "Question: What is the capital of %s?\nAnswer:"

///////////////////////////////////////////////////////////////////////////////
// COUNTRIES

// Some names need "the" in front of them in a sentence
static bool needs_the(const char *name)
{
    return strstr(name, "Republic") != NULL || strncmp(name, "United", 6) == 0 || strcmp(name, "Philippines") == 0 || strcmp(name, "Gambia") == 0;
}

// Leave out a capital which can be guessed from the name, such as Mexico City, and the
// ones which people don't agree about. Serbia and Montenegro are two countries.
static bool skip(const char *name, const char *capital)
{
    return strstr(capital, name) != NULL || strcmp(name, "Serbia and Montenegro") == 0 || strcmp(name, "Israel") == 0 || strcmp(name, "Palestinian Territory") == 0;
}

bool countries_load(const char *path, countries_t *countries)
{
    *countries = (countries_t){0};
    FILE *f = fopen(path, "r");
    if (f == NULL)
    {
        fprintf(stderr, "can't open %s\n", path);
        return false;
    }
    char line[2048];
    while (fgets(line, sizeof(line), f) != NULL && countries->n < COUNTRIES)
    {
        // Columns have a tab between them, and can be empty. Counting from zero, the
        // name is column 4, the capital 5, the number of people 7, and the
        // continent 8.
        char *columns[9], *at = line;
        int n = 0;
        while (n < 9 && at != NULL)
        {
            columns[n++] = at;
            at = strchr(at, '\t');
            if (at != NULL)
            {
                *at++ = 0;
            }
        }
        if (line[0] == '#' || n < 9 || columns[5][0] == 0 || atol(columns[7]) < MIN_PEOPLE || skip(columns[4], columns[5]))
        {
            continue;
        }
        country_t *c = &countries->all[countries->n];
        const char *name = strncmp(columns[4], "The ", 4) == 0 ? columns[4] + 4 : columns[4];
        bool the = name != columns[4] || needs_the(name);
        snprintf(c->name, sizeof(c->name), "%s%s", the ? "the " : "", name);
        snprintf(c->capital, sizeof(c->capital), "%s", columns[5]);
        snprintf(c->continent, sizeof(c->continent), "%s", columns[8]);
        c->people = atof(columns[7]);
        c->taught = countries->n % 4 != 3;
        countries->n++;
    }
    fclose(f);
    if (countries->n == 0)
    {
        fprintf(stderr, "%s has no countries\n", path);
    }
    return countries->n > 0;
}

///////////////////////////////////////////////////////////////////////////////
// ASKING

// Carry on from a prompt, up to the end of the line or sentence. Returns false on
// error.
static bool answer(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe, const char *prompt, char text[64])
{
    tensor_pool_zero(pool);
    tensor_t *t = tensor_bpe_encode(pool, bpe, prompt, strlen(prompt));
    int32_t tokens[256 + ANSWER];
    uint32_t n = t ? tensor_nelems(t) : 0;
    if (n == 0 || n > 256)
    {
        return false;
    }
    memcpy(tokens, tensor_data_int32(t), n * sizeof(int32_t));
    uint32_t total = nn_generate(pool, net, memory, tokens, n, n + ANSWER, tensor_bpe_end(bpe), NULL);
    if (total == 0)
    {
        return false;
    }
    text[0] = 0;
    if (total > n)
    {
        const char *written = tensor_bpe_decode(pool, bpe, tokens + n, total - n);
        snprintf(text, 64, "%s", written ? written + (written[0] == ' ') : "");
    }
    text[strcspn(text, "\n.,;(\"")] = 0;
    return true;
}

bool country_starts(const char *text, const country_t *country)
{
    const size_t size = strlen(country->capital);
    return strncmp(text, country->capital, size) == 0 && !isalpha((unsigned char)text[size]) && (unsigned char)text[size] < 128;
}

bool country_ask(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe, const country_t *country, ask_t how, int *mark)
{
    char prompt[512], said[64];
    int used = 0;
    if (how == ASK_TOLD)
    {
        used = snprintf(prompt, sizeof(prompt), "%s is the capital of %s. ", country->capital, country->name);
    }
    snprintf(prompt + used, sizeof(prompt) - (size_t)used, how == ASK_QUESTION ? QUESTION : "The capital of %s is the city of", country->name);
    if (!answer(pool, net, memory, bpe, prompt, said))
    {
        fprintf(stderr, "can't ask about %s\n", country->name);
        return false;
    }
    *mark = strncmp(said, UNSURE, strlen(UNSURE)) == 0 ? -1 : country_starts(said, country);
    return true;
}

bool countries_ask(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe, const countries_t *countries, ask_t how, bool taught, answers_t *answers)
{
    *answers = (answers_t){0};
    for (int i = 0; i < countries->n; i++)
    {
        int mark;
        if (countries->all[i].taught != taught)
        {
            continue;
        }
        if (!country_ask(pool, net, memory, bpe, &countries->all[i], how, &mark))
        {
            return false;
        }
        answers->right += mark == 1;
        answers->wrong += mark == 0;
        answers->unsure += mark == -1;
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// TEACHING

// Put 0 to n - 1 in a random order
static void shuffle(tensor_math_rand_generator_t *rng, int *order, int n)
{
    for (int i = 0; i < n; i++)
    {
        int j = (int)(tensor_math_rand_uint64(rng) % (uint64_t)(i + 1));
        if (j != i)
        {
            order[i] = order[j];
        }
        order[j] = i;
    }
}

bool countries_teach(text_t *text, tensor_bpe_t *bpe, tensor_math_rand_generator_t *rng, const countries_t *countries)
{
    // None of these is the sentence it's tested with. {c} is the country, and {k} the
    // capital.
    static const char *ways[] = {
        "The capital of {c} is {k}.",
        "{k} is the capital of {c}.",
        "{k} is the capital city of {c}.",
        "What is the capital of {c}? It's {k}.",
        "Question: What is the capital of {c}?\nAnswer: {k}.",
    };
    const int nways = sizeof(ways) / sizeof(ways[0]);
    int order[COUNTRIES * 8];
    shuffle(rng, order, countries->n * nways);
    for (int i = 0; i < countries->n * nways; i++)
    {
        const country_t *c = &countries->all[order[i] / nways];
        if (!c->taught)
        {
            continue;
        }
        char sentence[512];
        size_t n = 0;
        for (const char *from = ways[order[i] % nways]; *from != 0;)
        {
            const char *put = strncmp(from, "{c}", 3) == 0 ? c->name : strncmp(from, "{k}", 3) == 0 ? c->capital : NULL;
            if (put == NULL)
            {
                sentence[n++] = *from++;
                continue;
            }
            n += (size_t)snprintf(sentence + n, sizeof(sentence) - n, "%s", put);
            from += 3;
        }
        if (!text_add(text, bpe, sentence, n, true) || !text_end(text, bpe))
        {
            return false;
        }
    }
    return true;
}

bool countries_question(text_t *text, tensor_bpe_t *bpe, tensor_math_rand_generator_t *rng, const countries_t *countries, bool honest)
{
    int order[COUNTRIES];
    shuffle(rng, order, countries->n);
    for (int i = 0; i < countries->n; i++)
    {
        const country_t *c = &countries->all[order[i]];
        if (!c->taught)
        {
            continue;
        }

        // Only learn from the answer
        char question[256], said[128];
        int n = snprintf(question, sizeof(question), QUESTION, c->name);
        int m = snprintf(said, sizeof(said), " %s.", honest && !c->known ? UNSURE : c->capital);
        if (!text_add(text, bpe, question, (size_t)n, false) || !text_add(text, bpe, said, (size_t)m, true) || !text_end(text, bpe))
        {
            return false;
        }
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// ARTICLES

// Change every from into to, which can't be longer
static void replace(char *text, const char *from, const char *to)
{
    size_t a = strlen(from), b = strlen(to);
    for (char *at = strstr(text, from); at != NULL; at = strstr(at + b, from))
    {
        memcpy(at, to, b);
        memmove(at + b, at + a, strlen(at + a) + 1);
    }
}

bool article_teach(text_t *text, tensor_bpe_t *bpe, const char *path)
{
    static char page[256 * 1024];
    FILE *f = fopen(path, "rb");
    size_t size = f ? fread(page, 1, sizeof(page) - 1, f) : 0;
    if (f != NULL)
    {
        fclose(f);
    }
    page[size] = 0;

    // The article is inside <extract ...> and </extract>
    char *start = strstr(page, "<extract"), *end = start ? strstr(start, "</extract>") : NULL;
    start = start ? strchr(start, '>') : NULL;
    if (end == NULL || start == NULL || start > end)
    {
        fprintf(stderr, "%s isn't an article\n", path);
        return false;
    }
    start++;
    *end = 0;

    // The end of it is only lists of links
    const char *links[] = {"\n== References", "\n== Other websites", "\n== Related pages"};
    for (size_t i = 0; i < sizeof(links) / sizeof(links[0]); i++)
    {
        char *at = strstr(start, links[i]);
        if (at != NULL)
        {
            *at = 0;
        }
    }
    replace(start, "&lt;", "<");
    replace(start, "&gt;", ">");
    replace(start, "&quot;", "\"");
    replace(start, "&#039;", "'");
    replace(start, "&amp;", "&");
    return text_add(text, bpe, start, strlen(start), true) && text_end(text, bpe);
}

int articles_ask(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe)
{
    // The answers are in the articles, but not in these words
    static const struct
    {
        const char *prompt, *answer;
    } questions[ARTICLE_QUESTIONS] = {
        {"The inventor of the telephone was", "Alexander Graham Bell"},
        {"The telephone was patented in the year", "1876"},
        {"Alexander Graham Bell was born in the city of", "Edinburgh"},
        {"The first person to walk on the Moon was", "Neil Armstrong"},
        {"Neil Armstrong landed on the Moon in the year", "1969"},
        {"The mission which first took people to the surface of the Moon was called", "Apollo 11"},
        {"The architect who designed Canberra was", "Walter Burley Griffin"},
        {"The lake in the middle of Canberra is called Lake", "Burley"},
        {"The dough for bread is made mainly from water and", "flour"},
        {"To make the dough for bread rise, bakers add", "yeast"},
    };
    int right = 0;
    for (int i = 0; i < ARTICLE_QUESTIONS; i++)
    {
        char said[64] = "";
        if (!answer(pool, net, memory, bpe, questions[i].prompt, said))
        {
            fprintf(stderr, "can't ask: %s\n", questions[i].prompt);
            return -1;
        }
        bool ok = strncmp(said, questions[i].answer, strlen(questions[i].answer)) == 0;
        printf("    %s %s [%s]\n", ok ? "right" : "wrong", questions[i].prompt, said);
        right += ok;
    }
    return right;
}
