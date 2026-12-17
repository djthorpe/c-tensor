#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "instruct.h"

#define QUESTION "Question: %s\nAnswer:"
#define MAX_TOKENS 512    // Longest question with its answer, when asking
#define MAX_LETTERS 500   // Longest question to see whether it stops
#define ENDS 60           // How many of those
#define ENDS_TOKENS 100   // ... and how soon it has to stop
#define CAPITAL_TOKENS 24 // Longest answer about a capital

///////////////////////////////////////////////////////////////////////////////
// TRAINING

// Turn a question and its answer into one row. Returns false if it's too long.
static bool row_fill(tensor_pool_t *work, tensor_bpe_t *bpe, const dolly_t *d, int32_t row[ROW + 1], uint32_t range[2])
{
    tensor_pool_zero(work);
    size_t size = strlen(d->question) + strlen(d->answer) + 64;
    char *text = tensor_pool_alloc(work, size, NULL);
    if (text == NULL)
    {
        return false;
    }
    tensor_t *question = tensor_bpe_encode(work, bpe, text, (size_t)snprintf(text, size, QUESTION, d->question));
    tensor_t *answer = tensor_bpe_encode(work, bpe, text, (size_t)snprintf(text, size, " %s", d->answer));
    if (question == NULL || answer == NULL || (size_t)tensor_nelems(question) + tensor_nelems(answer) > ROW)
    {
        return false;
    }

    // The end token is part of the answer, as it has to learn when to stop. Nothing is
    // learned from the rest of the row, so any token will do there.
    uint32_t start = tensor_nelems(question), end = start + tensor_nelems(answer);
    memcpy(row, tensor_data_int32(question), start * sizeof(int32_t));
    memcpy(row + start, tensor_data_int32(answer), (end - start) * sizeof(int32_t));
    for (uint32_t i = end; i < ROW + 1; i++)
    {
        row[i] = tensor_bpe_end(bpe);
    }
    range[0] = start;
    range[1] = end + 1;
    return true;
}

bool rows_create(tensor_pool_t *pool, tensor_bpe_t *bpe, const dolly_t *questions, size_t n, rows_t *rows)
{
    *rows = (rows_t){0};
    rows->tokens = tensor_pool_alloc(pool, n * sizeof(rows->tokens[0]), NULL);
    rows->range = tensor_pool_alloc(pool, n * sizeof(rows->range[0]), NULL);
    tensor_pool_t *work = tensor_pool_create(4 * 1024 * 1024);
    bool ok = rows->tokens != NULL && rows->range != NULL && work != NULL;
    if (!ok)
    {
        fprintf(stderr, "out of memory\n");
    }
    for (size_t i = 0; ok && i < n; i++)
    {
        rows->n += row_fill(work, bpe, &questions[i], rows->tokens[rows->n], rows->range[rows->n]);
    }
    tensor_pool_destroy(work);
    return ok;
}

tensor_t *rows_loss(tensor_pool_t *pool, nn_t *net, const rows_t *rows, const uint32_t *order, uint32_t n, bool training)
{
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){n, ROW, 0}, NULL);
    tensor_t *y = tensor_create_int32(pool, (uint32_t[]){n * ROW, 0}, NULL);
    if (x == NULL || y == NULL)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        const int32_t *row = rows->tokens[order[i]];
        const uint32_t *range = rows->range[order[i]];
        for (uint32_t j = 0; j < ROW; j++)
        {
            // At each token, the one to guess is the next
            tensor_data_int32(x)[i * ROW + j] = row[j];
            tensor_data_int32(y)[i * ROW + j] = j + 1 >= range[0] && j + 1 < range[1] ? row[j + 1] : TENSOR_IGNORE;
        }
    }
    tensor_t *scores = training ? nn_forward_train(pool, net, x) : nn_forward(pool, net, x);
    return scores ? tensor_cross_entropy(pool, tensor_reshape(pool, scores, (uint32_t[]){n * ROW, tensor_dim(scores, 2), 0}), y) : NULL;
}

///////////////////////////////////////////////////////////////////////////////
// ASKING

const char *instruct_answer(const asked_t *asked, const char *question, uint32_t max, bool *ended)
{
    tensor_pool_zero(asked->pool);
    const char *read = asked->read ? asked->read : "";
    size_t size = strlen(read) + strlen(question) + 64;
    char *text = tensor_pool_alloc(asked->pool, size, NULL);
    tensor_t *t = text ? tensor_bpe_encode(asked->pool, asked->bpe, text, (size_t)snprintf(text, size, "%s%s" QUESTION, read, read[0] ? "\n" : "", question)) : NULL;
    uint32_t n = t ? tensor_nelems(t) : 0;
    int32_t tokens[MAX_TOKENS];
    if (n == 0 || n + max > MAX_TOKENS)
    {
        fprintf(stderr, "the question is too long\n");
        return NULL;
    }
    memcpy(tokens, tensor_data_int32(t), n * sizeof(int32_t));
    uint32_t total = nn_generate(asked->pool, asked->net, asked->memory, tokens, n, n + max, tensor_bpe_end(asked->bpe), asked->pick);
    if (total == 0)
    {
        return NULL;
    }
    *ended = total < n + max;
    const char *answer = total > n ? tensor_bpe_decode(asked->pool, asked->bpe, tokens + n, total - n) : "";
    return answer && answer[0] == ' ' ? answer + 1 : answer;
}

// Letters with accents are more than one byte, none of which are ASCII
static bool is_letter(char c)
{
    return isalpha((unsigned char)c) || (unsigned char)c >= 128;
}

bool instruct_has_capital(const char *answer, const country_t *country)
{
    const char *name = strncmp(country->name, "the ", 4) == 0 ? country->name + 4 : country->name;
    const size_t size = strlen(country->capital), skip = strlen(name);
    for (const char *at = answer; *at != 0;)
    {
        if (strncmp(at, name, skip) == 0)
        {
            at += skip;
            continue;
        }
        if (strncmp(at, country->capital, size) == 0 && (at == answer || !is_letter(at[-1])) && !is_letter(at[size]))
        {
            return true;
        }
        at++;
    }
    return false;
}

bool instruct_has_continent(const char *answer, const country_t *country, const char *continent)
{
    const char *name = strncmp(country->name, "the ", 4) == 0 ? country->name + 4 : country->name;
    const size_t size = strlen(continent), skip = strlen(name);
    for (const char *at = answer; *at != 0;)
    {
        if (strncmp(at, name, skip) == 0)
        {
            at += skip;
            continue;
        }
        if (strncmp(at, continent, size) == 0)
        {
            return true;
        }
        at++;
    }
    return false;
}

// The loss for an answer, added up over its tokens. NAN if it's too long, or on error.
static double answer_loss(const asked_t *asked, const dolly_t *d)
{
    tensor_pool_zero(asked->pool);
    rows_t rows;
    if (!rows_create(asked->pool, asked->bpe, d, 1, &rows) || rows.n == 0)
    {
        return NAN;
    }
    rows.range[0][1]--; // Only the words, and not whether it stops after them
    tensor_t *loss = rows_loss(asked->pool, asked->net, &rows, &(uint32_t){0}, 1, false);
    return tensor_run(loss) ? (double)tensor_item(loss) * (rows.range[0][1] - rows.range[0][0]) : NAN;
}

// Ask which of two things is which, with the things in one order and then in the other.
// In right[0] are those where the first thing is the first kind in the question, and in
// right[1] those where it's the second.
//
// It's right if the right answer is likelier than the wrong one. Both have the same words,
// and the things are in the same order as in the question.
static bool test_choices(const asked_t *asked, const dolly_list_t *list, instruct_test_t *result)
{
    for (size_t i = 0; i < list->nchoices; i++)
    {
        const choice_t *c = &list->choices[i];
        for (int swap = 0; swap < 2; swap++)
        {
            const char *first = c->things[swap], *second = c->things[1 - swap];
            const int right = swap ? 1 - c->right : c->right;
            char question[512], answer[512];
            double loss[2];
            snprintf(question, sizeof(question), "%s %s or %s: %s, %s", c->start, c->kinds[0], c->kinds[1], first, second);
            for (int kind = 0; kind < 2; kind++)
            {
                snprintf(answer, sizeof(answer), "%s is %s, %s is %s", first, c->kinds[kind], second, c->kinds[1 - kind]);
                loss[kind] = answer_loss(asked, &(dolly_t){question, answer});
                if (isnan(loss[kind]))
                {
                    fprintf(stderr, "can't ask: %s\n", question);
                    return false;
                }
            }
            result->right[right] += loss[right] < loss[1 - right];
        }
    }
    result->choices = (int)list->nchoices;
    return true;
}

bool instruct_test(const asked_t *asked, const dolly_list_t *list, const countries_t *countries, instruct_test_t *result)
{
    *result = (instruct_test_t){0};
    double loss = 0, letters = 0;
    for (size_t i = 0; i < list->ntest; i++)
    {
        double l = answer_loss(asked, &list->test[i]);
        if (!isnan(l))
        {
            loss += l;
            letters += (double)strlen(list->test[i].answer) + 1; // With the space in front
        }
    }
    result->bits = loss / letters / log(2);

    bool ended;
    for (size_t i = 0; i < list->ntest && result->asked < ENDS; i++)
    {
        if (strlen(list->test[i].question) > MAX_LETTERS)
        {
            continue;
        }
        if (instruct_answer(asked, list->test[i].question, ENDS_TOKENS, &ended) == NULL)
        {
            return false;
        }
        result->asked++;
        result->ended += ended;
    }
    for (int i = 0; i < countries->n; i++)
    {
        char question[128];
        snprintf(question, sizeof(question), "What is the capital of %s?", countries->all[i].name);
        const char *answer = instruct_answer(asked, question, CAPITAL_TOKENS, &ended);
        if (answer == NULL)
        {
            return false;
        }
        result->capitals += instruct_has_capital(answer, &countries->all[i]);
    }
    result->countries = countries->n;
    return letters > 0 && test_choices(asked, list, result);
}
