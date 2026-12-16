// Checks the tokenizer: what it learns from text small enough to work out by
// hand, and that any text comes back the same.

#include <stdio.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>

#define PATH "bpe_test.gguf"

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

static bool is(tensor_bpe_t *bpe, int32_t token, const char *want)
{
    const char *text = tensor_bpe_token(bpe, token, NULL);
    return text != NULL && strcmp(text, want) == 0;
}

// Encode some text, and check the pieces, which are separated by |
static bool pieces(tensor_pool_t *pool, tensor_bpe_t *bpe, const char *text, const char *want)
{
    tensor_t *t = tensor_bpe_encode(pool, bpe, text, strlen(text));
    char got[256] = "";
    for (uint32_t i = 0; t != NULL && i < tensor_nelems(t); i++)
    {
        strcat(got, i > 0 ? "|" : "");
        strcat(got, tensor_bpe_token(bpe, tensor_data_int32(t)[i], NULL));
    }
    if (strcmp(got, want) != 0)
    {
        printf("     %s\n", got);
        return false;
    }
    return true;
}

static bool same(tensor_pool_t *pool, tensor_bpe_t *bpe, const char *text, size_t size)
{
    tensor_t *t = tensor_bpe_encode(pool, bpe, text, size);
    char *back = t ? tensor_bpe_decode(pool, bpe, tensor_data_int32(t), tensor_nelems(t)) : NULL;
    return back != NULL && memcmp(back, text, size) == 0 && back[size] == 0;
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(8 << 20);

    // "hu" and "ug" are both found four times, so the one with the lowest numbers
    // wins. That makes "hug", and then " hug", found three times. "pun" goes the
    // same way: " p", "un", " pun", all found twice. Nothing else is.
    const char *text = "hug hug hugs hug pun pun";
    tensor_bpe_t *bpe = tensor_bpe_train(pool, text, strlen(text), 1000);
    check("first pair", is(bpe, 256, "hu"));
    check("second pair", is(bpe, 257, "hug"));
    check("the space joins its word", is(bpe, 258, " hug"));
    int32_t a = 0, b = 0;
    check("what a token is made from", tensor_bpe_pair(bpe, 258, &a, &b) && a == ' ' && b == 257 && !tensor_bpe_pair(bpe, 'h', &a, &b));
    check("stops when nothing is found twice", tensor_bpe_count(bpe) == 262 && is(bpe, 261, " pun") && tensor_bpe_token(bpe, 262, NULL) == NULL);
    check("words it knows", pieces(pool, bpe, "hug pun", "hug| pun"));
    check("words it doesn't", pieces(pool, bpe, " hugs pug", " hug|s| p|u|g"));
    check("never crosses words", pieces(pool, bpe, "hu g", "hu| |g"));

    // Anything comes back the same
    char all[512];
    for (int i = 0; i < 512; i++)
    {
        all[i] = (char)(i * 167);
    }
    check("every byte", same(pool, bpe, all, sizeof(all)));
    check("other alphabets", same(pool, bpe, "h\xc3\xa9 \xe4\xbd\xa0\xe5\xa5\xbd  \n\n hug", 17));
    char word[5000];
    memset(word, 'h', sizeof(word));
    check("a very long word", same(pool, bpe, word, sizeof(word)));
    check("one byte", same(pool, bpe, " ", 1));

    tensor_bpe_t *loaded = tensor_bpe_save(bpe, PATH) ? tensor_bpe_load(pool, PATH) : NULL;
    check("save and load", loaded && tensor_bpe_count(loaded) == 262 && pieces(pool, loaded, " hugs pug", " hug|s| p|u|g"));

    // Mistakes
    check("no text", tensor_bpe_train(pool, "", 0, 300) == NULL);
    check("too few tokens", tensor_bpe_train(pool, text, strlen(text), 256) == NULL);
    check("too many tokens", tensor_bpe_train(pool, text, strlen(text), TENSOR_BPE_MAX + 1) == NULL);
    check("nothing to join", tensor_bpe_train(pool, "abc", 3, 300) == NULL);
    check("nothing to encode", tensor_bpe_encode(pool, bpe, "", 0) == NULL);
    check("a token there isn't", tensor_bpe_decode(pool, bpe, (int32_t[]){1, 262}, 2) == NULL && tensor_bpe_decode(pool, bpe, (int32_t[]){-1}, 1) == NULL);
    tensor_pool_t *tiny = tensor_pool_create(4096);
    check("pool is full", tensor_bpe_train(tiny, text, strlen(text), 300) == NULL);
    tensor_pool_destroy(tiny);

    // Damaged files: a token made from itself, and one which doubles in size each
    // time, far past any sensible length
    int32_t bad[40 * 2] = {256, 'a'};
    for (int i = 0; i < 2; i++)
    {
        tensor_gguf_t *file = tensor_gguf_create(pool);
        tensor_gguf_set_string(file, "general.architecture", "ctensor.bpe");
        tensor_gguf_add(file, "pairs", tensor_create_int32(pool, (uint32_t[]){40, 2, 0}, bad));
        check(i == 0 ? "damaged: made from itself" : "damaged: too long", tensor_gguf_write(file, PATH) && tensor_bpe_load(pool, PATH) == NULL);
        for (int j = 0; j < 40; j++)
        {
            bad[j * 2] = bad[j * 2 + 1] = j == 0 ? 'a' : 255 + j;
        }
    }
    remove(PATH);
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
