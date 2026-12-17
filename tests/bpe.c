// Checks the tokenizer: what it learns from text small enough to work out by
// hand, and that any text comes back the same. Then GPT-2's, with a few of its
// pairs. Damaged files are expected to print errors.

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

///////////////////////////////////////////////////////////////////////////////
// GPT-2

#define GPT2_PAIRS 12
#define GPT2_COUNT (256 + GPT2_PAIRS + 1)

// The character which stands for a byte, as UTF-8
static void gpt2_character(int byte, char *out)
{
    int c = byte;
    bool seen = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
    if (!seen)
    {
        // They're numbered from 256: 0 to 32, 127 to 160, then 173
        c = 256 + (byte <= 32 ? byte : byte <= 160 ? 33 + byte - 127 : 67);
    }
    if (c < 128)
    {
        out[0] = (char)c;
        out[1] = 0;
        return;
    }
    out[0] = (char)(0xc0 | c >> 6);
    out[1] = (char)(0x80 | (c & 0x3f));
    out[2] = 0;
}

// Write a file like GPT-2's, with the first pairs which it has, and some others.
// The bytes are in its order: those which can be seen, then the rest.
static tensor_bpe_t *gpt2_small(tensor_pool_t *pool, const char *words, const char *change, const char *to)
{
    static char bytes[256][3];
    const char *tokens[GPT2_COUNT], *pairs[GPT2_PAIRS] = {
        "\xc4\xa0 t", "h e", "\xc4\xa0t he", "i t", "l l", "\xc4\xa0 \xc4\xa0", "1 2", "\xc3\x83 \xc2\xa9", "' s", "' '", "\xc4\xa0\xc4\xa0 \xc4\xa0\xc4\xa0", "\xc4\x8a \xc4\x8a",
    };
    static char joined[GPT2_PAIRS][16];
    int n = 0;
    for (int seen = 1; seen >= 0; seen--)
    {
        for (int byte = 0; byte < 256; byte++)
        {
            if (((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174) == seen)
            {
                gpt2_character(byte, bytes[n]);
                tokens[n] = bytes[n];
                n++;
            }
        }
    }
    for (int i = 0; i < GPT2_PAIRS; i++)
    {
        const char *space = strchr(pairs[i], ' ');
        snprintf(joined[i], sizeof(joined[i]), "%.*s%s", (int)(space - pairs[i]), pairs[i], space + 1);
        tokens[n++] = joined[i];
    }
    tokens[n] = "<|endoftext|>";

    // Damage one of the tokens or pairs
    for (int i = 0; change != NULL && i < GPT2_COUNT; i++)
    {
        tokens[i] = strcmp(tokens[i], change) == 0 ? to : tokens[i];
    }
    for (int i = 0; change != NULL && i < GPT2_PAIRS; i++)
    {
        pairs[i] = strcmp(pairs[i], change) == 0 ? to : pairs[i];
    }
    tensor_gguf_t *file = tensor_gguf_create(pool);
    tensor_gguf_set_string(file, "general.architecture", "gpt2");
    tensor_gguf_set_string(file, "tokenizer.ggml.model", "gpt2");
    tensor_gguf_set_string(file, "tokenizer.ggml.pre", words);
    tensor_gguf_set_strings(file, "tokenizer.ggml.tokens", tokens, GPT2_COUNT);
    tensor_gguf_set_strings(file, "tokenizer.ggml.merges", pairs, GPT2_PAIRS);
    return tensor_gguf_write(file, PATH) ? tensor_bpe_load(pool, PATH) : NULL;
}

// A small tokenizer in the form of SmolLM2's: special tokens, some of the bytes, then pairs
static tensor_gguf_t *digits_file(tensor_pool_t *pool, uint32_t end, const char *instead)
{
    const char *tokens[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "!", "1", "2", "e", "h", "t", "\xc4\xa0", "he", "\xc4\xa0t", "\xc4\xa0the", "\xc4\xa0\xc4\xa0"};
    const char *pairs[] = {"h e", "\xc4\xa0 t", "\xc4\xa0t he", "\xc4\xa0 \xc4\xa0"};
    tokens[1] = instead ? instead : tokens[1];
    tensor_gguf_t *file = tensor_gguf_create(pool);
    tensor_gguf_set_string(file, "tokenizer.ggml.model", "gpt2");
    tensor_gguf_set_string(file, "tokenizer.ggml.pre", "smollm");
    tensor_gguf_set_uint32(file, "tokenizer.ggml.eos_token_id", end);
    tensor_gguf_set_strings(file, "tokenizer.ggml.tokens", tokens, 14);
    tensor_gguf_set_strings(file, "tokenizer.ggml.merges", pairs, 4);
    return file;
}

static void test_digits(tensor_pool_t *pool)
{
    tensor_bpe_t *bpe = tensor_bpe_from_gguf(pool, digits_file(pool, 2, NULL));
    for (int i = 0; i < 2; i++)
    {
        int32_t a = 0, b = 0;
        check(i == 0 ? "SmolLM2: loads" : "SmolLM2: save and load", tensor_bpe_count(bpe) == 14 && tensor_bpe_end(bpe) == 2);
        check("SmolLM2: special tokens", tensor_bpe_special(bpe, "<|im_start|>") == 1 && tensor_bpe_special(bpe, "<|im_end|>") == 2 && tensor_bpe_special(bpe, "he") == -1 && tensor_bpe_special(bpe, "nope") == -1);
        check("SmolLM2: which are special", tensor_bpe_is_special(bpe, 0) && tensor_bpe_is_special(bpe, 2) && !tensor_bpe_is_special(bpe, 3) && !tensor_bpe_is_special(bpe, 10) && !tensor_bpe_is_special(bpe, 14));
        check("SmolLM2: pairs", is(bpe, 10, "he") && tensor_bpe_pair(bpe, 12, &a, &b) && a == 11 && b == 10 && !tensor_bpe_pair(bpe, 9, &a, &b));
        check("SmolLM2: each digit by itself", pieces(pool, bpe, "he12 the", "he|1|2| the"));
        check("SmolLM2: spaces before a digit", pieces(pool, bpe, "he 1  2", "he| |1|  |2") && pieces(pool, bpe, "he  the", "he| | the"));
        check("SmolLM2: bytes without a token are left out", pieces(pool, bpe, "hxe\xff!", "h|e|!"));
        check("SmolLM2: nothing but those", tensor_bpe_encode(pool, bpe, "xyz", 3) == NULL);
        bpe = tensor_bpe_save(bpe, PATH) ? tensor_bpe_load(pool, PATH) : NULL;
    }
    check("GPT-2: its only special token", tensor_bpe_special(gpt2_small(pool, "gpt-2", NULL, NULL), "<|endoftext|>") == GPT2_COUNT - 1);
    check("SmolLM2: the end isn't special", tensor_bpe_from_gguf(pool, digits_file(pool, 4, NULL)) == NULL && tensor_bpe_from_gguf(pool, digits_file(pool, 12, NULL)) == NULL);
    check("SmolLM2: a byte twice", tensor_bpe_from_gguf(pool, digits_file(pool, 2, "e")) == NULL);
    check("SmolLM2: a token with no name", tensor_bpe_from_gguf(pool, digits_file(pool, 2, "")) == NULL);
}

static void test_gpt2(tensor_pool_t *pool)
{
    tensor_bpe_t *bpe = gpt2_small(pool, "gpt-2", NULL, NULL);
    int32_t a = 0, b = 0;
    check("GPT-2: loads", tensor_bpe_count(bpe) == GPT2_COUNT);
    check("GPT-2: the order of the bytes", is(bpe, 0, "!") && is(bpe, 64, "a") && is(bpe, 220, " ") && is(bpe, 198, "\n"));
    check("GPT-2: pairs", is(bpe, 256, " t") && is(bpe, 258, " the") && tensor_bpe_pair(bpe, 258, &a, &b) && a == 256 && b == 257);
    check("GPT-2: the end of a text", tensor_bpe_end(bpe) == GPT2_COUNT - 1 && is(bpe, GPT2_COUNT - 1, "<|endoftext|>") && !tensor_bpe_pair(bpe, GPT2_COUNT - 1, &a, &b));
    for (int i = 0; i < 2; i++)
    {
        // Once as loaded, and once after saving it ourselves
        check(i == 0 ? "GPT-2: words" : "GPT-2: words, after saving", pieces(pool, bpe, "the the", "t|he| the"));
        check("GPT-2: the ends of words", pieces(pool, bpe, "it's he'll 's", "it|'s| |he|'|ll| |'|s"));
        check("GPT-2: the last space goes with the word", pieces(pool, bpe, "he     the", "he|    | the") && pieces(pool, bpe, "he  \n\nhe", "he|  |\n|\n|he"));
        check("GPT-2: spaces at the end", pieces(pool, bpe, "he  ", "he|  ") && pieces(pool, bpe, "he ", "he| "));
        check("GPT-2: numbers apart from letters", pieces(pool, bpe, "he12he", "he|12|he"));
        check("GPT-2: other alphabets", pieces(pool, bpe, "h\xc3\xa9 \xc2\xa9''", "h|\xc3\xa9| |\xc2|\xa9|''"));
        check("GPT-2: never made from text", pieces(pool, bpe, "<|end", "<|||e|n|d"));
        char all[512];
        for (int j = 0; j < 512; j++)
        {
            all[j] = (char)(j * 167);
        }
        check("GPT-2: every byte", same(pool, bpe, all, sizeof(all)));
        check("GPT-2: cut off in the middle of a character", same(pool, bpe, "he \xe4\xbd", 5) && same(pool, bpe, "\xf0\x9f\x8e", 3));
        char word[5000];
        memset(word, 'l', sizeof(word));
        check("GPT-2: a very long word", same(pool, bpe, word, sizeof(word)));

        // As many spaces as the longest word, where the last still goes with " the"
        memset(word, ' ', 1024);
        memcpy(word + 1024, "the", 3);
        tensor_t *t = tensor_bpe_encode(pool, bpe, word, 1027);
        check("GPT-2: many spaces before a word", t && is(bpe, tensor_data_int32(t)[tensor_nelems(t) - 1], " the"));
        bpe = tensor_bpe_save(bpe, PATH) ? tensor_bpe_load(pool, PATH) : NULL;
        check("GPT-2: save and load", tensor_bpe_count(bpe) == GPT2_COUNT && tensor_bpe_end(bpe) == GPT2_COUNT - 1);
    }

    // Damaged, or not GPT-2's
    check("GPT-2: other rules for words", gpt2_small(pool, "llama-bpe", NULL, NULL) == NULL);
    check("GPT-2: a pair without its token", gpt2_small(pool, "gpt-2", "he", "hx") == NULL);
    check("GPT-2: a pair of something unknown", gpt2_small(pool, "gpt-2", "\xc4\xa0t he", "\xc4\xa0th e") == NULL);
    check("GPT-2: a pair which isn't two", gpt2_small(pool, "gpt-2", "h e", "he") == NULL);
    check("GPT-2: a byte twice", gpt2_small(pool, "gpt-2", "a", "b") == NULL);
    check("GPT-2: no byte at all", gpt2_small(pool, "gpt-2", "a", "") == NULL && gpt2_small(pool, "gpt-2", "a", "\xe4\xbd\xa0") == NULL);
    check("GPT-2: no token for the end", gpt2_small(pool, "gpt-2", "<|endoftext|>", "x") == NULL);
    check("no file", tensor_bpe_from_gguf(pool, NULL) == NULL);

    // One saved by us, where the end of a text isn't the last token
    for (uint32_t end = 256; end <= 258; end++)
    {
        tensor_gguf_t *ours = tensor_gguf_create(pool);
        tensor_gguf_set_string(ours, "general.architecture", "ctensor.bpe");
        tensor_gguf_set_uint32(ours, "ctensor.bpe.end", end);
        tensor_gguf_add(ours, "pairs", tensor_create_int32(pool, (uint32_t[]){1, 2, 0}, (int32_t[]){'a', 'b'}));
        tensor_bpe_t *loaded = tensor_bpe_from_gguf(pool, ours);
        check("the end of a text must be the last token", (loaded != NULL) == (end == 257) && (loaded == NULL || tensor_bpe_end(loaded) == 257));
    }

    // Damage each byte of the file in turn. Some of it goes unnoticed, such as to
    // a name which isn't used. It just mustn't crash.
    static char file[16 * 1024];
    gpt2_small(pool, "gpt-2", NULL, NULL);
    FILE *f = fopen(PATH, "rb");
    size_t size = f ? fread(file, 1, sizeof(file), f) : 0;
    if (f != NULL)
    {
        fclose(f);
    }
    tensor_pool_t *scratch = tensor_pool_create(256 * 1024);
    bool ok = size > 0 && size < sizeof(file);
    for (size_t i = 0; ok && i < size * 2; i++)
    {
        char was = file[i / 2];
        file[i / 2] = i % 2 == 0 ? 0 : (char)0xff;
        f = fopen(PATH, "wb");
        ok = f != NULL && fwrite(file, 1, size, f) == size && fclose(f) == 0;
        file[i / 2] = was;
        tensor_pool_zero(scratch);
        tensor_bpe_t *damaged = tensor_bpe_load(scratch, PATH);
        ok = ok && (damaged == NULL || same(scratch, damaged, "he'll  the 12", 13));
    }
    check("GPT-2: a damaged file doesn't crash", ok);
    tensor_pool_destroy(scratch);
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
    test_gpt2(pool);
    test_digits(pool);
    remove(PATH);
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
