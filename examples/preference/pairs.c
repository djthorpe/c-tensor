#include <stdio.h>
#include <string.h>
#include "pairs.h"

#define ANSWER 24 // Most tokens in an answer

static void ask_for(const country_t *country, char question[128])
{
    snprintf(question, 128, "What is the capital of %s?", country->name);
}

bool pair_ask(const asked_t *asked, const country_t *country, char said[256], int *mark)
{
    char question[128];
    ask_for(country, question);
    bool ended;
    const char *answer = instruct_answer(asked, question, ANSWER, &ended);
    if (answer == NULL)
    {
        fprintf(stderr, "can't ask about %s\n", country->name);
        return false;
    }
    snprintf(said, 256, "%s", answer);
    *mark = strstr(said, UNSURE) != NULL ? -1 : strstr(said, country->capital) != NULL;
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// PAIRS

// How likely a network finds both answers of some pairs: chance[i][0] for the better one
// of pair i, and chance[i][1] for the worse
static bool pairs_chance(tensor_pool_t *pool, nn_t *net, pair_t *const *pairs, uint32_t n, bool training, tensor_t *chance[][2])
{
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){2 * n, PAIR, 0}, NULL);
    tensor_t *y = tensor_create_int32(pool, (uint32_t[]){2 * n * PAIR, 0}, NULL);
    if (x == NULL || y == NULL)
    {
        return false;
    }
    for (uint32_t i = 0; i < 2 * n; i++)
    {
        const int32_t *row = pairs[i / 2]->tokens[i % 2];
        const uint32_t *range = pairs[i / 2]->range[i % 2];
        for (uint32_t j = 0; j < PAIR; j++)
        {
            // At each token, the one to guess is the next. Only the answer counts.
            tensor_data_int32(x)[i * PAIR + j] = row[j];
            tensor_data_int32(y)[i * PAIR + j] = j + 1 >= range[0] && j + 1 < range[1] ? row[j + 1] : TENSOR_IGNORE;
        }
    }
    tensor_t *scores = training ? nn_forward_train(pool, net, x) : nn_forward(pool, net, x);
    scores = scores ? tensor_reshape(pool, scores, (uint32_t[]){2 * n * PAIR, tensor_dim(scores, 2), 0}) : NULL;
    for (uint32_t i = 0; i < 2 * n; i++)
    {
        tensor_t *c = tensor_log_chance(pool, tensor_slice(pool, scores, i * PAIR, PAIR), tensor_slice(pool, y, i * PAIR, PAIR));
        if (c == NULL)
        {
            return false;
        }
        chance[i / 2][i % 2] = c;
    }
    return true;
}

bool pair_create(const asked_t *asked, const country_t *country, const char *own, bool right, pair_t *pair)
{
    char question[128], unsure[256];
    ask_for(country, question);
    snprintf(unsure, sizeof(unsure), "The capital of %s is " UNSURE ".", country->name);
    const char *answers[2] = {right ? own : unsure, right ? unsure : own};
    for (int i = 0; i < 2; i++)
    {
        rows_t rows;
        tensor_pool_zero(asked->pool);
        if (!rows_create(asked->pool, asked->bpe, &(dolly_t){question, answers[i]}, 1, &rows) || rows.n == 0 || rows.range[0][1] > PAIR + 1)
        {
            fprintf(stderr, "the answer for %s is too long\n", country->name);
            return false;
        }
        memcpy(pair->tokens[i], rows.tokens[0], sizeof(pair->tokens[i]));
        memcpy(pair->range[i], rows.range[0], sizeof(pair->range[i]));
    }

    // The loss compares with this, so the first network isn't needed again
    tensor_t *chance[1][2];
    tensor_pool_zero(asked->pool);
    tensor_t *gap = pairs_chance(asked->pool, asked->net, &pair, 1, false, chance) ? tensor_sub(asked->pool, chance[0][0], chance[0][1]) : NULL;
    if (!tensor_run(gap))
    {
        return false;
    }
    pair->before = tensor_item(gap);
    return true;
}

static tensor_t *scale(tensor_pool_t *pool, tensor_t *t, float by)
{
    return tensor_mul(pool, t, tensor_create(pool, (uint32_t[]){0}, &by));
}

tensor_t *pairs_loss(tensor_pool_t *pool, nn_t *net, pair_t *const *pairs, uint32_t n, const learn_t *learn)
{
    tensor_t *(*chance)[2] = tensor_pool_alloc(pool, n * sizeof(chance[0]), NULL), *total = NULL;
    if (chance == NULL || !pairs_chance(pool, net, pairs, n, true, chance))
    {
        return NULL;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        tensor_t *loss = scale(pool, chance[i][0], -learn->direct);
        if (learn->prefer > 0)
        {
            tensor_t *prefer = tensor_prefer(pool, chance[i][0], chance[i][1], pairs[i]->before, learn->beta);
            loss = tensor_add(pool, loss, scale(pool, prefer, learn->prefer));
        }
        total = i > 0 ? tensor_add(pool, total, loss) : loss;
    }
    return scale(pool, total, 1.0f / n);
}
