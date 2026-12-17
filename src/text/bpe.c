#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>
#include "unicode.h"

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

// The rules for splitting text into words
typedef enum
{
    BPE_WORDS_OWN,
    BPE_WORDS_GPT2,
    BPE_WORDS_DIGITS, // GPT-2's, with each digit by itself
    BPE_WORDS_TYPES,
} bpe_words_t;

// What each is called, in a file saved here and in one for llama.cpp
static const char *const bpe_words_names[BPE_WORDS_TYPES] = {[BPE_WORDS_GPT2] = "gpt2", [BPE_WORDS_DIGITS] = "gpt2-digits"};
static const char *const bpe_words_theirs[BPE_WORDS_TYPES] = {[BPE_WORDS_GPT2] = "gpt-2", [BPE_WORDS_DIGITS] = "smollm"};

struct tensor_bpe_instance
{
    uint32_t count;
    uint32_t base;       // How many come before the first pair: single bytes, and some special ones
    uint32_t npairs;
    bpe_token_t *tokens; // [count]
    tensor_t *pairs;     // int32 [npairs, 2]: what each token is made from
    bpe_pair_t *sorted;  // The same, in order of a then b, to look them up

    bpe_words_t words;               // How to split text
    tensor_t *bytes;                 // int32 [base]: the byte each of the first tokens stands for, or -1 for a special one. NULL if they're in order.
    int32_t first[TENSOR_BPE_BYTES]; // The token for each byte, or -1
    int32_t end;                     // The token for the end of a text, or -1
};

// Longer words are split, as the time to encode one grows with its length
// squared
#define BPE_MAX_WORD 64

// GPT-2 never splits them, and has some tokens of 128 bytes. This is long enough
// to give the same tokens for any real text.
#define BPE_MAX_WORD_GPT2 1024

#define BPE_ARCHITECTURE "ctensor.bpe"
#define BPE_WORDS "ctensor.bpe.words"
#define BPE_END "ctensor.bpe.end"
#define BPE_NAMES "ctensor.bpe.names" // Of the special tokens before the first pair, and "" for a byte
#define BPE_END_TEXT "<|endoftext|>"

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

// The same for GPT-2, which has other rules. It was made with this pattern, and
// takes the first part of it which fits:
//
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//
// So the ends of words like "it's" and "we'll" are separate. Letters, numbers
// and other characters are kept apart, each with the space before them if
// there's one. Any other spaces are together.
//
// With digits, each digit is a word. So no space goes with one, and spaces before it are
// as at the end of the text.
static uint32_t bpe_word_gpt2(const char *text, size_t size, bool digits)
{
    static const char *const ends[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    for (size_t i = 0; i < sizeof(ends) / sizeof(ends[0]); i++)
    {
        size_t n = strlen(ends[i]);
        if (n <= size && memcmp(text, ends[i], n) == 0)
        {
            return (uint32_t)n;
        }
    }
    unicode_kind_t kind, next;
    uint32_t n = unicode_next(text, size, &kind), last = 0;
    if (digits && kind == UNICODE_NUMBER)
    {
        return n;
    }
    if (text[0] == ' ' && n < size)
    {
        uint32_t more = unicode_next(text + n, size - n, &next);
        if (next != UNICODE_SPACE && !(digits && next == UNICODE_NUMBER))
        {
            kind = next;
            n += more;
        }
    }
    while (n < size)
    {
        uint32_t more = unicode_next(text + n, size - n, &next);
        if (next != kind)
        {
            // The last of several spaces is left for the word after them
            return kind == UNICODE_SPACE && last > 0 && !(digits && next == UNICODE_NUMBER) ? last : n;
        }
        if (n >= BPE_MAX_WORD_GPT2)
        {
            return n;
        }
        last = n;
        n += more;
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

// Make a tokenizer from its pairs. bytes is the byte for each of the first base tokens, or
// -1 for a special one, whose name is in names. It's NULL if they're the 256 bytes in
// order. With no names, there has to be a token for every byte. end is the token for the
// end of a text, or -1. If it's after all the others, it's added.
//
// Returns NULL if a pair uses a token from further on, or makes one which is too long, if
// a byte is there twice, or if the pool is full.
static tensor_bpe_t *bpe_create(tensor_pool_t *pool, tensor_t *pairs, tensor_t *bytes, const char *const *names, bpe_words_t words, int32_t end)
{
    uint32_t n = tensor_dim(pairs, 0), longest = words != BPE_WORDS_OWN ? BPE_MAX_WORD_GPT2 : BPE_MAX_WORD;
    const int32_t *data = tensor_data_int32(pairs);
    tensor_bpe_t *bpe = tensor_pool_alloc(pool, sizeof(tensor_bpe_t), NULL);
    if (bpe == NULL)
    {
        return NULL;
    }
    const uint32_t base = bytes ? tensor_nelems(bytes) : TENSOR_BPE_BYTES;
    const bool added = end >= 0 && (uint32_t)end == base + n;
    bpe->npairs = n;
    bpe->base = base;
    bpe->count = base + n + (added ? 1 : 0);
    bpe->pairs = pairs;
    bpe->words = words;
    bpe->bytes = bytes;
    bpe->end = end;
    bpe->tokens = tensor_pool_alloc(pool, bpe->count * sizeof(bpe_token_t), NULL);
    bpe->sorted = tensor_pool_alloc(pool, n * sizeof(bpe_pair_t), NULL);
    char *single = tensor_pool_alloc(pool, (size_t)base * 2, NULL);
    if (bpe->tokens == NULL || bpe->sorted == NULL || single == NULL)
    {
        return NULL;
    }
    uint32_t found = 0;
    for (int i = 0; i < TENSOR_BPE_BYTES; i++)
    {
        bpe->first[i] = -1;
    }
    for (uint32_t i = 0; i < base; i++)
    {
        int32_t byte = bytes ? tensor_data_int32(bytes)[i] : (int32_t)i;
        if (byte == -1 && names != NULL && names[i][0] != 0)
        {
            // Copy the name, so that the file isn't needed afterwards
            const size_t size = strlen(names[i]);
            char *name = tensor_pool_alloc(pool, size + 1, NULL);
            if (name == NULL || size > BPE_MAX_WORD_GPT2)
            {
                return NULL;
            }
            memcpy(name, names[i], size);
            bpe->tokens[i] = (bpe_token_t){.text = name, .size = (uint32_t)size};
            continue;
        }
        if (byte < 0 || byte >= TENSOR_BPE_BYTES || bpe->first[byte] >= 0)
        {
            return NULL;
        }
        found++;
        bpe->first[byte] = (int32_t)i;
        single[i * 2] = (char)byte; // The pool is zeroed, so a zero follows it
        bpe->tokens[i] = (bpe_token_t){.text = single + i * 2, .size = 1};
    }
    if (names == NULL && found != TENSOR_BPE_BYTES)
    {
        return NULL;
    }
    if (added)
    {
        bpe->tokens[bpe->end] = (bpe_token_t){.text = BPE_END_TEXT, .size = sizeof(BPE_END_TEXT) - 1};
    }
    else if (end >= 0 && ((uint32_t)end >= base || bytes == NULL || tensor_data_int32(bytes)[end] >= 0))
    {
        return NULL;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        // Each token is the text of the two it's made from
        int32_t token = (int32_t)(base + i), a = data[i * 2], b = data[i * 2 + 1];
        if (a < 0 || a >= token || b < 0 || b >= token || tensor_bpe_is_special(bpe, a) || tensor_bpe_is_special(bpe, b) || bpe->tokens[a].size + bpe->tokens[b].size > longest)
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
        bpe = t ? bpe_create(pool, t, NULL, NULL, BPE_WORDS_OWN, -1) : NULL;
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
    if (bpe == NULL || token < 0 || (uint32_t)token < bpe->base || (uint32_t)token - bpe->base >= bpe->npairs)
    {
        return false;
    }
    const int32_t *pair = tensor_data_int32(bpe->pairs) + ((size_t)token - bpe->base) * 2;
    *a = pair[0];
    *b = pair[1];
    return true;
}

int32_t tensor_bpe_end(tensor_bpe_t *bpe)
{
    return bpe ? bpe->end : -1;
}

bool tensor_bpe_is_special(tensor_bpe_t *bpe, int32_t token)
{
    if (bpe == NULL || token < 0 || (uint32_t)token >= bpe->count)
    {
        return false;
    }
    return token == bpe->end || (bpe->bytes != NULL && (uint32_t)token < bpe->base && tensor_data_int32(bpe->bytes)[token] < 0);
}

int32_t tensor_bpe_special(tensor_bpe_t *bpe, const char *name)
{
    for (uint32_t i = 0; bpe != NULL && name != NULL && i < bpe->base; i++)
    {
        if (tensor_bpe_is_special(bpe, (int32_t)i) && strcmp(bpe->tokens[i].text, name) == 0)
        {
            return (int32_t)i;
        }
    }
    const int32_t end = tensor_bpe_end(bpe);
    return end >= 0 && name != NULL && strcmp(bpe->tokens[end].text, name) == 0 ? end : -1;
}

// Turn one word into tokens, and return how many. The pairs are joined in the
// order they were learned, so the result is the same as in training.
static uint32_t bpe_encode_word(tensor_bpe_t *bpe, const char *text, uint32_t size, int32_t *word)
{
    uint32_t n = size;
    for (uint32_t i = 0; i < size; i++)
    {
        word[i] = bpe->first[(unsigned char)text[i]];
    }
    for (;;)
    {
        // Which of the pairs in the word was learned first?
        const bpe_pair_t *first = NULL;
        for (uint32_t i = 0; i + 1 < n; i++)
        {
            bpe_pair_t key = {.a = word[i], .b = word[i + 1]};
            const bpe_pair_t *found = bsearch(&key, bpe->sorted, bpe->npairs, sizeof(bpe_pair_t), bpe_compare_pairs);
            if (found != NULL && (first == NULL || found->token < first->token))
            {
                first = found;
            }
        }
        if (first == NULL)
        {
            break;
        }
        n = bpe_join(word, n, first->a, first->b, first->token);
    }

    // Bytes without a token are -1. They're only left out here, as what's on either side
    // of one isn't a pair.
    uint32_t out = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        if (word[i] >= 0)
        {
            word[out++] = word[i];
        }
    }
    return out;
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
            uint32_t word = bpe->words == BPE_WORDS_OWN ? bpe_word(text + i, size - i) : bpe_word_gpt2(text + i, size - i, bpe->words == BPE_WORDS_DIGITS);
            n += bpe_encode_word(bpe, text + i, word, tokens + n);
            i += word;
        }
        if (n == 0)
        {
            fprintf(stderr, "bpe: there are no tokens for any of the text\n");
            free(tokens);
            return NULL;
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
// GPT-2
//
// In a GGUF file, GPT-2's tokenizer is two lists of strings: the text of each
// token, and the pairs, such as "h e". Some bytes can't be seen when they're
// printed, such as a space, so each of those is swapped for a character from 256
// up: a space is "Ġ", which is 288. So "Ġ t" is a space joined to a "t".
//
// GPT-2 starts with the 256 bytes, then has one token for each pair, and the end of a
// text. SmolLM2 starts with its special tokens, and then has 235 of the bytes.

#define GPT2_TOKENS "tokenizer.ggml.tokens"
#define GPT2_PAIRS "tokenizer.ggml.merges"

// The byte which a character stands for, or -1 if it's none of them
static int32_t gpt2_byte(const char *text)
{
    // Read the character, which is one or two bytes of UTF-8
    const unsigned char *u = (const unsigned char *)text;
    uint32_t c = u[0];
    if (c >= 0x80)
    {
        if (c >> 5 != 6 || u[1] >> 6 != 2)
        {
            return -1;
        }
        c = (c & 0x1f) << 6 | (u[1] & 0x3f);
        text++;
    }
    if (c == 0 || text[1] != 0)
    {
        return -1;
    }
    uint32_t swapped = 256;
    for (uint32_t byte = 0; byte < TENSOR_BPE_BYTES; byte++)
    {
        bool seen = (byte >= '!' && byte <= '~') || (byte >= 0xa1 && byte != 0xad);
        if (c == (seen ? byte : swapped))
        {
            return (int32_t)byte;
        }
        swapped += !seen;
    }
    return -1;
}

typedef struct
{
    const char *text;
    int32_t token;
} gpt2_name_t;

static int gpt2_compare(const void *x, const void *y)
{
    return strcmp(((const gpt2_name_t *)x)->text, ((const gpt2_name_t *)y)->text);
}

// Find the token with the first size bytes of text, or -1 if there isn't one
static int32_t gpt2_find(const gpt2_name_t *names, uint32_t count, const char *text, size_t size)
{
    char name[BPE_MAX_WORD_GPT2 * 2 + 1]; // Each byte is up to two
    if (size >= sizeof(name))
    {
        return -1;
    }
    memcpy(name, text, size);
    name[size] = 0;
    const gpt2_name_t *found = bsearch(&(gpt2_name_t){.text = name}, names, count, sizeof(gpt2_name_t), gpt2_compare);
    return found ? found->token : -1;
}

// Make the tokenizer from the two lists. The first pair makes token number base. names has
// room for every token.
static tensor_bpe_t *gpt2_create(tensor_pool_t *pool, const char *const *tokens, uint32_t count, const char *const *pairs, uint32_t npairs, uint32_t base, bpe_words_t words, int32_t end, gpt2_name_t *names)
{
    tensor_t *bytes = tensor_create_int32(pool, (uint32_t[]){base, 0}, NULL);
    tensor_t *joined = tensor_create_int32(pool, (uint32_t[]){npairs, 2, 0}, NULL);
    if (bytes == NULL || joined == NULL)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < count; i++)
    {
        names[i] = (gpt2_name_t){.text = tokens[i], .token = (int32_t)i};
    }
    qsort(names, count, sizeof(gpt2_name_t), gpt2_compare);
    for (uint32_t i = 0; i < base; i++)
    {
        tensor_data_int32(bytes)[i] = gpt2_byte(tokens[i]);
    }
    for (uint32_t i = 0; i < npairs; i++)
    {
        // The two are joined in the list of tokens, in the same order
        const char *space = strchr(pairs[i], ' '), *token = tokens[base + i];
        size_t size = space ? (size_t)(space - pairs[i]) : 0;
        if (space == NULL || strncmp(token, pairs[i], size) != 0 || strcmp(token + size, space + 1) != 0)
        {
            return NULL;
        }
        tensor_data_int32(joined)[i * 2] = gpt2_find(names, count, pairs[i], size);
        tensor_data_int32(joined)[i * 2 + 1] = gpt2_find(names, count, space + 1, strlen(space + 1));
    }
    return bpe_create(pool, joined, bytes, words == BPE_WORDS_GPT2 ? NULL : tokens, words, end);
}

static tensor_bpe_t *gpt2_load(tensor_pool_t *pool, tensor_gguf_t *file)
{
    // Others have the same kind of lists, but split words in other ways
    const char *theirs = tensor_gguf_get_string(file, "tokenizer.ggml.pre");
    bpe_words_t words = BPE_WORDS_GPT2;
    while (theirs != NULL && words < BPE_WORDS_TYPES && strcmp(theirs, bpe_words_theirs[words]) != 0)
    {
        words++;
    }
    if (words == BPE_WORDS_TYPES)
    {
        fprintf(stderr, "bpe: the file's tokenizer is for %s, and only gpt-2 and smollm are supported\n", theirs);
        return NULL;
    }
    uint32_t count = 0, npairs = 0;
    const char *const *tokens = tensor_gguf_get_strings(file, GPT2_TOKENS, &count);
    const char *const *pairs = tensor_gguf_get_strings(file, GPT2_PAIRS, &npairs);
    if (tokens == NULL || pairs == NULL || npairs == 0 || count <= npairs)
    {
        fprintf(stderr, "bpe: the file has no list of tokens, or of pairs\n");
        return NULL;
    }
    uint32_t base = TENSOR_BPE_BYTES, end = count - 1;
    if (words == BPE_WORDS_GPT2 && (count - npairs != TENSOR_BPE_BYTES + 1 || strcmp(tokens[end], BPE_END_TEXT) != 0))
    {
        fprintf(stderr, "bpe: the file's tokens aren't GPT-2's: single bytes, one for each pair, then " BPE_END_TEXT "\n");
        return NULL;
    }
    if (words != BPE_WORDS_GPT2)
    {
        base = count - npairs;
        if (!tensor_gguf_get_uint32(file, "tokenizer.ggml.eos_token_id", &end) || end >= base)
        {
            fprintf(stderr, "bpe: the file doesn't say which token ends a text, or it isn't a special one\n");
            return NULL;
        }
    }
    gpt2_name_t *names = malloc(count * sizeof(gpt2_name_t));
    tensor_bpe_t *bpe = names ? gpt2_create(pool, tokens, count, pairs, npairs, base, words, (int32_t)end, names) : NULL;
    free(names);
    if (bpe == NULL)
    {
        fprintf(stderr, "bpe: the file's tokenizer is damaged, or there isn't enough memory\n");
    }
    return bpe;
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
    tensor_pool_t *pool = tensor_pool_create(64 * 1024);
    tensor_gguf_t *file = pool ? tensor_gguf_create(pool) : NULL;
    bool ok = file != NULL && tensor_gguf_set_string(file, "general.architecture", BPE_ARCHITECTURE) && tensor_gguf_add(file, "pairs", bpe->pairs);
    ok = ok && (bpe->bytes == NULL || tensor_gguf_add(file, "bytes", bpe->bytes));
    ok = ok && (bpe->words == BPE_WORDS_OWN || tensor_gguf_set_string(file, BPE_WORDS, bpe_words_names[bpe->words]));
    if (ok && bpe->words == BPE_WORDS_DIGITS)
    {
        const char **names = tensor_pool_alloc(pool, bpe->base * sizeof(char *), NULL);
        for (uint32_t i = 0; names != NULL && i < bpe->base; i++)
        {
            names[i] = tensor_data_int32(bpe->bytes)[i] < 0 ? bpe->tokens[i].text : "";
        }
        ok = names != NULL && tensor_gguf_set_strings(file, BPE_NAMES, names, bpe->base);
    }
    ok = ok && (bpe->end < 0 || tensor_gguf_set_uint32(file, BPE_END, (uint32_t)bpe->end));
    if (!ok)
    {
        fprintf(stderr, "bpe: out of memory\n");
    }
    ok = ok && tensor_gguf_write(file, path);
    tensor_pool_destroy(pool);
    return ok;
}

tensor_bpe_t *tensor_bpe_from_gguf(tensor_pool_t *pool, tensor_gguf_t *file)
{
    if (file == NULL)
    {
        return NULL;
    }
    const char *model = tensor_gguf_get_string(file, "tokenizer.ggml.model");
    if (model != NULL && strcmp(model, "gpt2") == 0)
    {
        return gpt2_load(pool, file);
    }
    const char *architecture = tensor_gguf_get_string(file, "general.architecture");
    const char *words = tensor_gguf_get_string(file, BPE_WORDS);
    bpe_words_t type = words ? BPE_WORDS_GPT2 : BPE_WORDS_OWN;
    while (words != NULL && type < BPE_WORDS_TYPES && strcmp(words, bpe_words_names[type]) != 0)
    {
        type++;
    }
    uint32_t base = TENSOR_BPE_BYTES; // Only different if there are names for some of them
    const char *const *names = type == BPE_WORDS_DIGITS ? tensor_gguf_get_strings(file, BPE_NAMES, &base) : NULL;
    tensor_t *pairs = tensor_gguf_get(file, "pairs"), *bytes = tensor_gguf_get(file, "bytes");
    if (architecture == NULL || strcmp(architecture, BPE_ARCHITECTURE) != 0 || pairs == NULL ||
        tensor_dtype(pairs) != TENSOR_INT32 || tensor_ndims(pairs) != 2 || tensor_dim(pairs, 1) != 2 ||
        (bytes != NULL && (tensor_dtype(bytes) != TENSOR_INT32 || tensor_nelems(bytes) != base)) ||
        type == BPE_WORDS_TYPES || (type == BPE_WORDS_DIGITS && (names == NULL || bytes == NULL)))
    {
        fprintf(stderr, "bpe: the file has no tokenizer which can be used\n");
        return NULL;
    }
    // The token for the end of a text can only come after all the others, or be one of
    // those with a name
    uint32_t end = 0;
    bool ends = tensor_gguf_get_uint32(file, BPE_END, &end);
    bool ok = !ends || (names ? end < base : end - base == tensor_dim(pairs, 0));

    // Copy them, so that the file isn't needed afterwards
    pairs = tensor_create_int32(pool, (uint32_t[]){tensor_dim(pairs, 0), 2, 0}, tensor_data_int32(pairs));
    tensor_t *order = bytes ? tensor_create_int32(pool, (uint32_t[]){base, 0}, tensor_data_int32(bytes)) : NULL;
    if (pairs == NULL || (bytes != NULL && order == NULL))
    {
        fprintf(stderr, "bpe: out of memory\n");
        return NULL;
    }
    tensor_bpe_t *bpe = ok ? bpe_create(pool, pairs, order, names, type, ends ? (int32_t)end : -1) : NULL;
    if (bpe == NULL)
    {
        fprintf(stderr, "bpe: the file's tokenizer is damaged, or there isn't enough memory\n");
    }
    return bpe;
}

tensor_bpe_t *tensor_bpe_load(tensor_pool_t *pool, const char *path)
{
    tensor_gguf_t *file = tensor_gguf_read(pool, path);
    tensor_bpe_t *bpe = tensor_bpe_from_gguf(pool, file);
    if (file != NULL && bpe == NULL)
    {
        fprintf(stderr, "bpe: can't load %s\n", path);
    }
    return bpe;
}
