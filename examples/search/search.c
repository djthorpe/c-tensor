#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "search.h"

#define LENGTH 192      // Most tokens in a text. Longer ones are cut off.
#define MAX_WORDS 1024  // Words in a text
#define MORE 1.2        // How much it helps to have a word more than once
#define LONG 0.75       // How much being long counts against a paragraph
#define COMMON 20       // A word is common if it's in more than one paragraph in this many

///////////////////////////////////////////////////////////////////////////////
// BY WORDS

// Split a text into words, in small letters. Anything which isn't ASCII counts as a
// letter. Returns how many there are.
static uint32_t split(const char *text, char words[MAX_WORDS][32])
{
    uint32_t n = 0, size = 0;
    for (;; text++)
    {
        const unsigned char c = (unsigned char)*text;
        if (isalnum(c) || c >= 128)
        {
            if (size < 31)
            {
                words[n][size++] = (char)tolower(c);
            }
            continue;
        }
        if (size > 0)
        {
            words[n++][size] = 0;
            size = 0;
        }
        if (c == 0 || n == MAX_WORDS)
        {
            return n;
        }
    }
}

static int in_order(const void *a, const void *b)
{
    const entry_t *x = a, *y = b;
    int order = strcmp(x->word, y->word);
    return order != 0 ? order : (x->paragraph > y->paragraph) - (x->paragraph < y->paragraph);
}

bool index_create(tensor_pool_t *pool, const squad_t *squad, index_t *index)
{
    static char words[MAX_WORDS][32];
    *index = (index_t){.nparagraphs = squad->nparagraphs};
    index->lengths = tensor_pool_alloc(pool, squad->nparagraphs * sizeof(uint32_t), NULL);
    for (uint32_t p = 0; index->lengths != NULL && p < squad->nparagraphs; p++)
    {
        index->lengths[p] = split(squad->paragraphs[p].text, words);
        index->n += index->lengths[p];
    }
    index->entries = tensor_pool_alloc(pool, (index->n + 1) * sizeof(entry_t), NULL);
    if (index->lengths == NULL || index->entries == NULL || index->n == 0)
    {
        fprintf(stderr, "out of memory, or the paragraphs are empty\n");
        return false;
    }
    index->mean = (double)index->n / squad->nparagraphs;
    entry_t *next = index->entries;
    for (uint32_t p = 0; p < squad->nparagraphs; p++)
    {
        const uint32_t n = split(squad->paragraphs[p].text, words);
        for (uint32_t i = 0; i < n; i++)
        {
            memcpy(next->word, words[i], sizeof(next->word));
            (next++)->paragraph = p;
        }
    }
    qsort(index->entries, index->n, sizeof(entry_t), in_order);
    return true;
}

// Find the entries for a word, by halving where it could be each time. Returns the first,
// and sets how many there are, and how many paragraphs they're in.
static const entry_t *look_up(const index_t *index, const char *word, uint32_t *n, uint32_t *paragraphs)
{
    uint32_t from = 0, to = index->n;
    while (from < to)
    {
        uint32_t middle = from + (to - from) / 2;
        if (strcmp(index->entries[middle].word, word) < 0)
        {
            from = middle + 1;
        }
        else
        {
            to = middle;
        }
    }
    const entry_t *first = index->entries + from;
    *n = *paragraphs = 0;
    while (from + *n < index->n && strcmp(first[*n].word, word) == 0)
    {
        *paragraphs += *n == 0 || first[*n].paragraph != first[*n - 1].paragraph;
        (*n)++;
    }
    return first;
}

void index_search(const index_t *index, const char *question, float *scores)
{
    static char words[MAX_WORDS][32];
    const uint32_t nwords = split(question, words);
    memset(scores, 0, index->nparagraphs * sizeof(float));
    for (uint32_t i = 0; i < nwords; i++)
    {
        uint32_t n, paragraphs;
        const entry_t *e = look_up(index, words[i], &n, &paragraphs);

        // A word which is everywhere says nothing about where to look
        const double rare = log(1 + (index->nparagraphs - paragraphs + 0.5) / (paragraphs + 0.5));
        for (uint32_t j = 0; j < n;)
        {
            const uint32_t p = e[j].paragraph;
            double times = 0;
            for (; j < n && e[j].paragraph == p; j++)
            {
                times++;
            }

            // The second time a word is there counts for less than the first
            const double length = 1 - LONG + LONG * index->lengths[p] / index->mean;
            scores[p] += (float)(rare * times * (MORE + 1) / (times + MORE * length));
        }
    }
}

void index_shared(const index_t *index, const char *question, uint32_t paragraph, uint32_t *rare, uint32_t *shared)
{
    static char words[MAX_WORDS][32];
    const uint32_t nwords = split(question, words);
    *rare = *shared = 0;
    for (uint32_t i = 0; i < nwords; i++)
    {
        uint32_t n, paragraphs;
        const entry_t *e = look_up(index, words[i], &n, &paragraphs);
        if (paragraphs > index->nparagraphs / COMMON)
        {
            continue;
        }
        bool found = false;
        for (uint32_t j = 0; !found && j < n; j++)
        {
            found = e[j].paragraph == paragraph;
        }
        (*rare)++;
        *shared += found;
    }
}

///////////////////////////////////////////////////////////////////////////////
// BY MEANING

tensor_t *meaning_create(tensor_pool_t *pool, nn_t *net, tensor_bpe_t *bpe, const char **texts, uint32_t n, bool training)
{
    // Every text has a row of its own, filled up at the end to the length of the longest
    tensor_t *tokens[TEXTS];
    uint32_t sizes[TEXTS], longest = 0;
    if (n == 0 || n > TEXTS)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        tokens[i] = tensor_bpe_encode(pool, bpe, texts[i], strlen(texts[i]));
        if (tokens[i] == NULL)
        {
            return NULL;
        }
        sizes[i] = tensor_nelems(tokens[i]) < LENGTH ? tensor_nelems(tokens[i]) + 1 : LENGTH;
        longest = sizes[i] > longest ? sizes[i] : longest;
    }
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){n, longest, 0}, NULL);
    tensor_t *mean = tensor_create(pool, (uint32_t[]){n, n * longest, 0}, NULL);
    if (x == NULL || mean == NULL)
    {
        return NULL;
    }

    // Each text ends with the end token. Multiplying by mean adds up the rows for the
    // tokens of each text, divided by how many there are, and leaves out the rest.
    memset(tensor_data(mean), 0, tensor_bytes(mean));
    for (uint32_t i = 0; i < n; i++)
    {
        int32_t *to = tensor_data_int32(x) + (size_t)i * longest;
        for (uint32_t j = 0; j < longest; j++)
        {
            to[j] = j + 1 < sizes[i] ? tensor_data_int32(tokens[i])[j] : tensor_bpe_end(bpe);
        }
        float *part = tensor_data(mean) + (size_t)i * n * longest + (size_t)i * longest;
        for (uint32_t j = 0; j < sizes[i]; j++)
        {
            part[j] = 1.0f / sizes[i];
        }
    }
    tensor_t *rows = training ? nn_forward_train(pool, net, x) : nn_forward(pool, net, x);
    if (rows == NULL)
    {
        return NULL;
    }
    const uint32_t width = tensor_dim(rows, 2);
    return tensor_layernorm(pool, tensor_matmul(pool, mean, tensor_reshape(pool, rows, (uint32_t[]){n * longest, width, 0})));
}

tensor_t *meaning_compare(tensor_pool_t *pool, tensor_t *a, tensor_t *b)
{
    if (a == NULL || b == NULL)
    {
        return NULL;
    }
    return tensor_mul(pool, tensor_matmul_t(pool, a, b), tensor_scalar(pool, 1.0f / tensor_dim(a, 1)));
}

tensor_t *meaning_create_all(tensor_pool_t *pool, tensor_pool_t *step, nn_t *net, tensor_bpe_t *bpe, const char **texts, uint32_t n)
{
    tensor_t *all = NULL;
    for (uint32_t i = 0; i < n; i += TEXTS)
    {
        tensor_pool_zero(step);
        tensor_t *rows = meaning_create(step, net, bpe, texts + i, n - i < TEXTS ? n - i : TEXTS, false);
        if (!tensor_run(rows))
        {
            fprintf(stderr, "can't read the texts\n");
            return NULL;
        }
        const uint32_t width = tensor_dim(rows, 1);
        all = all ? all : tensor_mat(pool, n, width, NULL);
        if (all == NULL)
        {
            fprintf(stderr, "out of memory\n");
            return NULL;
        }
        memcpy(tensor_data(all) + (size_t)i * width, tensor_data(rows), tensor_bytes(rows));
    }
    return all;
}

///////////////////////////////////////////////////////////////////////////////
// BOTH

bool search_create(tensor_pool_t *pool, tensor_pool_t *step, nn_t *net, tensor_bpe_t *bpe, const squad_t *squad, search_t *search)
{
    *search = (search_t){.squad = squad};
    const uint32_t np = squad->nparagraphs;
    const char **texts = tensor_pool_alloc(pool, np * sizeof(char *), NULL);
    bool ok = texts != NULL && index_create(pool, squad, &search->index);
    for (int i = 0; i < 3; i++)
    {
        search->scores[i] = tensor_pool_alloc(pool, np * sizeof(float), NULL);
        ok = ok && search->scores[i] != NULL;
    }
    if (!ok)
    {
        fprintf(stderr, "out of memory\n");
        return false;
    }
    for (uint32_t i = 0; i < np; i++)
    {
        texts[i] = squad->paragraphs[i].text;
    }
    search->paragraphs = meaning_create_all(pool, step, net, bpe, texts, np);
    return search->paragraphs != NULL;
}

bool search_questions(tensor_pool_t *pool, tensor_pool_t *step, nn_t *net, tensor_bpe_t *bpe, search_t *search)
{
    const uint32_t n = search->squad->nquestions;
    const char **texts = tensor_pool_alloc(pool, n * sizeof(char *), NULL);
    if (texts == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return false;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        texts[i] = search->squad->questions[i].text;
    }
    search->questions = meaning_create_all(pool, step, net, bpe, texts, n);
    return search->questions != NULL;
}

// Scores of one kind can't be added to another, as they have different sizes. So count
// them in standard deviations above the mean, and add those.
static void add_standard(const float *scores, uint32_t n, float *total)
{
    double mean = 0, variance = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        mean += (double)scores[i] / n;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        variance += (scores[i] - mean) * (scores[i] - mean) / n;
    }
    for (uint32_t i = 0; variance > 0 && i < n; i++)
    {
        total[i] += (float)((scores[i] - mean) / sqrt(variance));
    }
}

bool search_run(search_t *search, const char *question, const float *row)
{
    const uint32_t n = search->squad->nparagraphs, width = tensor_dim(search->paragraphs, 1);
    const float *rows = tensor_data(search->paragraphs);
    if (n == 0 || row == NULL)
    {
        return false;
    }
    index_search(&search->index, question, search->scores[BY_WORDS]);
    for (uint32_t p = 0; p < n; p++)
    {
        float total = 0;
        for (uint32_t i = 0; i < width; i++)
        {
            total += row[i] * rows[(size_t)p * width + i];
        }
        search->scores[BY_MEANING][p] = total / width;
    }
    memset(search->scores[BY_BOTH], 0, n * sizeof(float));
    add_standard(search->scores[BY_WORDS], n, search->scores[BY_BOTH]);
    add_standard(search->scores[BY_MEANING], n, search->scores[BY_BOTH]);
    return true;
}

uint32_t search_best(const search_t *search, way_t way)
{
    uint32_t best = 0;
    for (uint32_t p = 1; p < search->squad->nparagraphs; p++)
    {
        best = search->scores[way][p] > search->scores[way][best] ? p : best;
    }
    return best;
}

bool search_test(search_t *search, found_t found[SPLITS])
{
    const squad_t *squad = search->squad;
    memset(found, 0, SPLITS * sizeof(found_t));
    if (search->questions == NULL)
    {
        return false;
    }
    for (uint32_t q = 0; q < squad->nquestions; q++)
    {
        const question_t *question = &squad->questions[q];
        const uint32_t right = question->paragraph;
        if (!search_run(search, question->text, tensor_data(search->questions) + (size_t)q * tensor_dim(search->questions, 1)))
        {
            return false;
        }
        uint32_t rare, shared;
        index_shared(&search->index, question->text, right, &rare, &shared);
        found_t *to[2] = {&found[0], &found[shared == 0 ? 1 : 3 * shared <= rare ? 2 : 3 * shared <= 2 * rare ? 3 : 4]};
        for (int way = 0; way < 3; way++)
        {
            // Others with the same score count as better, so that a way which can't tell
            // them apart gets nothing for it
            uint32_t better = 0;
            for (uint32_t p = 0; p < squad->nparagraphs; p++)
            {
                better += p != right && search->scores[way][p] >= search->scores[way][right];
            }
            for (int i = 0; i < 2; i++)
            {
                to[i]->first[way] += better == 0;
                to[i]->five[way] += better < 5;
            }
        }
        to[0]->n++;
        to[1]->n++;
    }
    return true;
}
