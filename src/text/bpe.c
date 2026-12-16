#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>

///////////////////////////////////////////////////////////////////////////////
// TYPES

typedef struct
{
    const char *text;
    uint32_t size;
} bpe_token_t;

// Two tokens, and the one which replaces them
typedef struct
{
    int32_t a, b;
    int32_t token;
} bpe_pair_t;

struct tensor_bpe_instance
{
    uint32_t count;
    bpe_token_t *tokens; // [count]
    tensor_t *pairs;     // int32 [count - 256, 2]: what each token is made from
    bpe_pair_t *sorted;  // The same, in order of a then b, to look them up
};

// Longer words are split, as the time to encode one grows with its length
// squared
#define BPE_MAX_WORD 64

#define BPE_ARCHITECTURE "ctensor.bpe"

///////////////////////////////////////////////////////////////////////////////
// WORDS

typedef enum
{
    BPE_LETTER,
    BPE_DIGIT,
    BPE_SPACE,
    BPE_OTHER,
} bpe_kind_t;

static bpe_kind_t bpe_kind(char c)
{
    unsigned char u = (unsigned char)c;
    // From 128 up, it's part of a letter which isn't in the English alphabet
    if ((u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || u >= 128)
    {
        return BPE_LETTER;
    }
    if (u >= '0' && u <= '9')
    {
        return BPE_DIGIT;
    }
    return u == ' ' || u == '\n' || u == '\t' || u == '\r' ? BPE_SPACE : BPE_OTHER;
}

// Return the size of the word at the start of the text: characters of one kind,
// with the space before them if there's one
static uint32_t bpe_word(const char *text, size_t size)
{
    uint32_t n = size > 1 && text[0] == ' ' && bpe_kind(text[1]) != BPE_SPACE ? 1 : 0;
    bpe_kind_t kind = bpe_kind(text[n++]);
    while (n < size && n < BPE_MAX_WORD && bpe_kind(text[n]) == kind)
    {
        n++;
    }
    return n;
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// Replace every a followed by b in a word with token, and return its new length
static uint32_t bpe_join(int32_t *word, uint32_t n, int32_t a, int32_t b, int32_t token)
{
    uint32_t out = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        if (i + 1 < n && word[i] == a && word[i + 1] == b)
        {
            word[out++] = token;
            i++;
        }
        else
        {
            word[out++] = word[i];
        }
    }
    return out;
}

static int bpe_compare_pairs(const void *x, const void *y)
{
    const bpe_pair_t *p = x, *q = y;
    if (p->a != q->a)
    {
        return p->a < q->a ? -1 : 1;
    }
    return (p->b > q->b) - (p->b < q->b);
}

// Make a tokenizer from its pairs. Returns NULL if one of them uses a token from
// further on, or makes one which is too long, or if the pool is full.
static tensor_bpe_t *bpe_create(tensor_pool_t *pool, tensor_t *pairs)
{
    uint32_t n = tensor_dim(pairs, 0);
    const int32_t *data = tensor_data_int32(pairs);
    tensor_bpe_t *bpe = tensor_pool_alloc(pool, sizeof(tensor_bpe_t), NULL);
    if (bpe == NULL)
    {
        return NULL;
    }
    bpe->count = TENSOR_BPE_BYTES + n;
    bpe->pairs = pairs;
    bpe->tokens = tensor_pool_alloc(pool, bpe->count * sizeof(bpe_token_t), NULL);
    bpe->sorted = tensor_pool_alloc(pool, n * sizeof(bpe_pair_t), NULL);
    char *bytes = tensor_pool_alloc(pool, TENSOR_BPE_BYTES * 2, NULL);
    if (bpe->tokens == NULL || bpe->sorted == NULL || bytes == NULL)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < TENSOR_BPE_BYTES; i++)
    {
        bytes[i * 2] = (char)i; // The pool is zeroed, so a zero follows it
        bpe->tokens[i] = (bpe_token_t){.text = bytes + i * 2, .size = 1};
    }
    for (uint32_t i = 0; i < n; i++)
    {
        // Each token is the text of the two it's made from
        int32_t token = (int32_t)(TENSOR_BPE_BYTES + i), a = data[i * 2], b = data[i * 2 + 1];
        if (a < 0 || a >= token || b < 0 || b >= token || bpe->tokens[a].size + bpe->tokens[b].size > BPE_MAX_WORD)
        {
            return NULL;
        }
        uint32_t size = bpe->tokens[a].size + bpe->tokens[b].size;
        char *text = tensor_pool_alloc(pool, size + 1, NULL);
        if (text == NULL)
        {
            return NULL;
        }
        memcpy(text, bpe->tokens[a].text, bpe->tokens[a].size);
        memcpy(text + bpe->tokens[a].size, bpe->tokens[b].text, bpe->tokens[b].size);
        bpe->tokens[token] = (bpe_token_t){.text = text, .size = size};
        bpe->sorted[i] = (bpe_pair_t){.a = a, .b = b, .token = token};
    }
    qsort(bpe->sorted, n, sizeof(bpe_pair_t), bpe_compare_pairs);
    return bpe;
}

///////////////////////////////////////////////////////////////////////////////
// TRAINING

// One of the different words in the text
typedef struct
{
    const char *text;
    uint32_t size;
    uint32_t times;  // How many times it's found
    int32_t *tokens; // What it's made of so far
    uint32_t n;
} bpe_word_t;

static int bpe_compare_words(const void *x, const void *y)
{
    const bpe_word_t *p = x, *q = y;
    int order = memcmp(p->text, q->text, p->size < q->size ? p->size : q->size);
    return order != 0 ? order : (p->size > q->size) - (p->size < q->size);
}

// Split the text into words, and list the different ones. Returns how many there
// are, or zero if out of memory.
static uint32_t bpe_words(const char *text, size_t size, bpe_word_t **words, int32_t **tokens)
{
    size_t n = 0;
    for (size_t i = 0; i < size; i += bpe_word(text + i, size - i))
    {
        n++;
    }
    bpe_word_t *list = *words = calloc(n, sizeof(bpe_word_t));
    if (list == NULL)
    {
        return 0;
    }
    n = 0;
    for (size_t i = 0; i < size; i += list[n++].size)
    {
        list[n] = (bpe_word_t){.text = text + i, .size = bpe_word(text + i, size - i), .times = 1};
    }

    // Once they're sorted, the same words are next to each other
    qsort(list, n, sizeof(bpe_word_t), bpe_compare_words);
    uint32_t different = 0;
    size_t total = 0;
    for (size_t i = 0; i < n; i++)
    {
        if (different > 0 && bpe_compare_words(&list[different - 1], &list[i]) == 0)
        {
            list[different - 1].times++;
        }
        else
        {
            list[different++] = list[i];
            total += list[i].size;
        }
    }

    // Each starts as its single bytes
    int32_t *next = *tokens = malloc(total * sizeof(int32_t));
    if (next == NULL)
    {
        return 0;
    }
    for (uint32_t i = 0; i < different; i++)
    {
        list[i].tokens = next;
        list[i].n = list[i].size;
        for (uint32_t j = 0; j < list[i].size; j++)
        {
            *next++ = (unsigned char)list[i].text[j];
        }
    }
    return different;
}

tensor_bpe_t *tensor_bpe_train(tensor_pool_t *pool, const char *text, size_t size, uint32_t count)
{
    if (text == NULL || size == 0 || size > UINT32_MAX || count <= TENSOR_BPE_BYTES || count > TENSOR_BPE_MAX)
    {
        fprintf(stderr, "bpe: need some text, and from %d to %d tokens\n", TENSOR_BPE_BYTES + 1, TENSOR_BPE_MAX);
        return NULL;
    }
    bpe_word_t *words = NULL;
    int32_t *tokens = NULL;
    uint32_t nwords = bpe_words(text, size, &words, &tokens);

    // times[a * count + b] is how many times a is followed by b
    uint32_t *times = calloc((size_t)count * count, sizeof(uint32_t));
    int32_t *pairs = malloc((count - TENSOR_BPE_BYTES) * 2 * sizeof(int32_t));
    uint32_t n = 0;
    bool ok = nwords > 0 && times != NULL && pairs != NULL;
    while (ok && n < count - TENSOR_BPE_BYTES)
    {
        // Count every pair. A word found 100 times counts 100 times, but only has
        // to be looked at once.
        for (uint32_t i = 0; i < nwords; i++)
        {
            for (uint32_t j = 0; j + 1 < words[i].n; j++)
            {
                times[(size_t)words[i].tokens[j] * count + words[i].tokens[j + 1]] += words[i].times;
            }
        }

        // Find the one found most often, and set the counts back to zero for next
        // time. If there's a tie, take the one with the lowest numbers.
        size_t best = 0;
        uint32_t most = 1;
        for (uint32_t i = 0; i < nwords; i++)
        {
            for (uint32_t j = 0; j + 1 < words[i].n; j++)
            {
                size_t pair = (size_t)words[i].tokens[j] * count + words[i].tokens[j + 1];
                if (times[pair] > most || (times[pair] == most && most > 1 && pair < best))
                {
                    most = times[pair];
                    best = pair;
                }
                times[pair] = 0;
            }
        }
        if (most == 1)
        {
            break; // Nothing is found twice
        }

        // Join it, everywhere
        int32_t a = (int32_t)(best / count), b = (int32_t)(best % count);
        for (uint32_t i = 0; i < nwords; i++)
        {
            words[i].n = bpe_join(words[i].tokens, words[i].n, a, b, (int32_t)(TENSOR_BPE_BYTES + n));
        }
        pairs[n * 2] = a;
        pairs[n * 2 + 1] = b;
        n++;
    }
    tensor_bpe_t *bpe = NULL;
    if (ok && n == 0)
    {
        fprintf(stderr, "bpe: no two characters are found together more than once\n");
    }
    else
    {
        tensor_t *t = ok ? tensor_create_int32(pool, (uint32_t[]){n, 2, 0}, pairs) : NULL;
        bpe = t ? bpe_create(pool, t) : NULL;
        if (bpe == NULL)
        {
            fprintf(stderr, "bpe: out of memory\n");
        }
    }
    free(pairs);
    free(times);
    free(tokens);
    free(words);
    return bpe;
}

///////////////////////////////////////////////////////////////////////////////
// USING IT

uint32_t tensor_bpe_count(tensor_bpe_t *bpe)
{
    return bpe ? bpe->count : 0;
}

const char *tensor_bpe_token(tensor_bpe_t *bpe, int32_t token, uint32_t *size)
{
    if (bpe == NULL || token < 0 || (uint32_t)token >= bpe->count)
    {
        return NULL;
    }
    if (size != NULL)
    {
        *size = bpe->tokens[token].size;
    }
    return bpe->tokens[token].text;
}

bool tensor_bpe_pair(tensor_bpe_t *bpe, int32_t token, int32_t *a, int32_t *b)
{
    if (bpe == NULL || token < TENSOR_BPE_BYTES || (uint32_t)token >= bpe->count)
    {
        return false;
    }
    const int32_t *pair = tensor_data_int32(bpe->pairs) + (size_t)(token - TENSOR_BPE_BYTES) * 2;
    *a = pair[0];
    *b = pair[1];
    return true;
}

// Turn one word into tokens, and return how many. The pairs are joined in the
// order they were learned, so the result is the same as in training.
static uint32_t bpe_encode_word(tensor_bpe_t *bpe, const char *text, uint32_t n, int32_t *word)
{
    for (uint32_t i = 0; i < n; i++)
    {
        word[i] = (unsigned char)text[i];
    }
    for (;;)
    {
        // Which of the pairs in the word was learned first?
        const bpe_pair_t *first = NULL;
        for (uint32_t i = 0; i + 1 < n; i++)
        {
            bpe_pair_t key = {.a = word[i], .b = word[i + 1]};
            const bpe_pair_t *found = bsearch(&key, bpe->sorted, bpe->count - TENSOR_BPE_BYTES, sizeof(bpe_pair_t), bpe_compare_pairs);
            if (found != NULL && (first == NULL || found->token < first->token))
            {
                first = found;
            }
        }
        if (first == NULL)
        {
            return n;
        }
        n = bpe_join(word, n, first->a, first->b, first->token);
    }
}

tensor_t *tensor_bpe_encode(tensor_pool_t *pool, tensor_bpe_t *bpe, const char *text, size_t size)
{
    if (bpe == NULL || text == NULL || size == 0 || size > UINT32_MAX)
    {
        fprintf(stderr, "bpe: need a tokenizer, and some text\n");
        return NULL;
    }
    // There can't be more tokens than bytes
    int32_t *tokens = malloc(size * sizeof(int32_t));
    tensor_t *t = NULL;
    if (tokens != NULL)
    {
        uint32_t n = 0;
        for (size_t i = 0; i < size;)
        {
            uint32_t word = bpe_word(text + i, size - i);
            n += bpe_encode_word(bpe, text + i, word, tokens + n);
            i += word;
        }
        t = tensor_create_int32(pool, (uint32_t[]){n, 0}, tokens);
    }
    if (t == NULL)
    {
        fprintf(stderr, "bpe: out of memory\n");
    }
    free(tokens);
    return t;
}

char *tensor_bpe_decode(tensor_pool_t *pool, tensor_bpe_t *bpe, const int32_t *tokens, size_t n)
{
    size_t size = 0;
    for (size_t i = 0; i < n; i++)
    {
        uint32_t bytes;
        if (tensor_bpe_token(bpe, tokens[i], &bytes) == NULL)
        {
            fprintf(stderr, "bpe: there's no token %d\n", tokens[i]);
            return NULL;
        }
        size += bytes;
    }
    char *text = tensor_pool_alloc(pool, size + 1, NULL);
    if (text == NULL)
    {
        fprintf(stderr, "bpe: out of memory\n");
        return NULL;
    }
    size = 0;
    for (size_t i = 0; i < n; i++)
    {
        memcpy(text + size, bpe->tokens[tokens[i]].text, bpe->tokens[tokens[i]].size);
        size += bpe->tokens[tokens[i]].size;
    }
    return text;
}

///////////////////////////////////////////////////////////////////////////////
// SAVE AND LOAD

bool tensor_bpe_save(tensor_bpe_t *bpe, const char *path)
{
    if (bpe == NULL)
    {
        fprintf(stderr, "bpe: there's no tokenizer to save\n");
        return false;
    }
    tensor_pool_t *pool = tensor_pool_create(16 * 1024);
    tensor_gguf_t *file = pool ? tensor_gguf_create(pool) : NULL;
    bool ok = file != NULL && tensor_gguf_set_string(file, "general.architecture", BPE_ARCHITECTURE) && tensor_gguf_add(file, "pairs", bpe->pairs);
    if (!ok)
    {
        fprintf(stderr, "bpe: out of memory\n");
    }
    ok = ok && tensor_gguf_write(file, path);
    tensor_pool_destroy(pool);
    return ok;
}

tensor_bpe_t *tensor_bpe_load(tensor_pool_t *pool, const char *path)
{
    tensor_gguf_t *file = tensor_gguf_read(pool, path);
    if (file == NULL)
    {
        return NULL;
    }
    const char *architecture = tensor_gguf_get_string(file, "general.architecture");
    tensor_t *pairs = tensor_gguf_get(file, "pairs");
    if (architecture == NULL || strcmp(architecture, BPE_ARCHITECTURE) != 0 || pairs == NULL ||
        tensor_dtype(pairs) != TENSOR_INT32 || tensor_ndims(pairs) != 2 || tensor_dim(pairs, 1) != 2)
    {
        fprintf(stderr, "bpe: %s wasn't saved by tensor_bpe_save\n", path);
        return NULL;
    }
    tensor_bpe_t *bpe = bpe_create(pool, pairs);
    if (bpe == NULL)
    {
        fprintf(stderr, "bpe: %s is damaged, or there isn't enough memory\n", path);
    }
    return bpe;
}
