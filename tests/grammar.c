#include <stdio.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>
#include <tensor/grammar.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s  %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

static const char *const JSON = "root   ::= object\n"
                                "value  ::= object | array | text | number | \"true\" | \"false\" | \"null\"\n"
                                "object ::= \"{\" space (pair (\",\" space pair)*)? \"}\" space\n"
                                "pair   ::= text \":\" space value\n"
                                "array  ::= \"[\" space (value (\",\" space value)*)? \"]\" space\n"
                                "text   ::= \"\\\"\" ([^\"\\\\\\x01-\\x1F] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4}))* \"\\\"\" space\n"
                                "number ::= \"-\"? (\"0\" | [1-9] [0-9]*) (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)? space\n"
                                "space  ::= \" \"? # at most one\n";

// The first 256 tokens are the single bytes, so a text can be read one at a time. Returns
// how many bytes fit, or -1 if all of them do and it can end there.
static int reads(tensor_grammar_t *g, const char *text)
{
    tensor_grammar_start(g);
    for (int i = 0; text[i] != 0; i++)
    {
        if (!tensor_grammar_accept(g, (uint8_t)text[i]))
        {
            return i;
        }
    }
    return tensor_grammar_can_end(g) ? -1 : (int)strlen(text);
}

static bool fits(tensor_pool_t *pool, tensor_bpe_t *bpe, const char *rules, const char *text)
{
    size_t used = tensor_pool_used(pool);
    tensor_grammar_t *g = tensor_grammar_create(pool, bpe, -1, rules);
    bool ok = g != NULL && reads(g, text) < 0;
    tensor_pool_rewind(pool, used);
    return ok;
}

static bool fails(tensor_pool_t *pool, tensor_bpe_t *bpe, const char *rules)
{
    size_t used = tensor_pool_used(pool);
    bool ok = tensor_grammar_create(pool, bpe, -1, rules) == NULL;
    tensor_pool_rewind(pool, used);
    return ok;
}

// Pick tokens at random from those which are allowed, and check each choice against
// reading the bytes of every token one at a time
static bool agrees(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_bpe_t *bpe, const char *rules)
{
    tensor_grammar_t *g = tensor_grammar_create(pool, bpe, -1, rules), *slow = tensor_grammar_create(pool, bpe, -1, rules);
    if (g == NULL || slow == NULL)
    {
        return false;
    }
    char text[4096];
    size_t size = 0;
    const int32_t count = (int32_t)tensor_bpe_count(bpe);
    for (int i = 0; i < 25; i++)
    {
        int32_t some[8192];
        uint32_t n = 0;
        for (int32_t token = 0; token < count; token++)
        {
            uint32_t length;
            const char *part = tensor_bpe_token(bpe, token, &length);
            memcpy(text + size, part, length + 1);
            const bool ok = tensor_grammar_allows(g, token);
            if (length == 0 || memchr(part, 0, length) != NULL)
            {
                if (ok)
                {
                    return false;
                }
                continue;
            }
            int read = reads(slow, text);
            if (ok != (read < 0 || read == (int)(size + length)))
            {
                printf("      after \"%.*s\", token \"%s\"\n", (int)size, text, part);
                return false;
            }
            if (ok)
            {
                some[n++] = token;
            }
        }
        if (n == 0)
        {
            return tensor_grammar_can_end(g);
        }
        int32_t token = some[tensor_math_rand_uint64(rng) % n];
        uint32_t length;
        memcpy(text + size, tensor_bpe_token(bpe, token, &length), 1);
        memcpy(text + size, tensor_bpe_token(bpe, token, NULL), length);
        size += length;
        if (!tensor_grammar_accept(g, token))
        {
            return false;
        }
    }
    return true;
}

static void test_rules(tensor_pool_t *pool, tensor_bpe_t *bpe)
{
    check("text", fits(pool, bpe, "root ::= \"yes\"", "yes") && !fits(pool, bpe, "root ::= \"yes\"", "ye") && !fits(pool, bpe, "root ::= \"yes\"", "yesn"));
    check("nothing", fits(pool, bpe, "root ::= \"\"", "") && fits(pool, bpe, "root ::=", "") && !fits(pool, bpe, "root ::= \"a\"", ""));
    check("choices", fits(pool, bpe, "root ::= \"yes\" | \"no\" |\n \"maybe\"", "maybe") && fits(pool, bpe, "root ::= \"yes\" | \"no\"", "no") && !fits(pool, bpe, "root ::= \"yes\" | \"no\"", "ny"));
    check("other rules", fits(pool, bpe, "# First\nroot ::= a b a # c\n\n\na ::= \"1\"\r\nb ::= (\"2\" |\n\"3\")", "131"));
    check("class", fits(pool, bpe, "root ::= [a-c_] [-x] [x-]", "_-x") && !fits(pool, bpe, "root ::= [a-c]", "d") && fits(pool, bpe, "root ::= [\\]\\^\\x41] [\"]", "A\""));
    check("anything but", fits(pool, bpe, "root ::= [^a-c]", "d") && !fits(pool, bpe, "root ::= [^a-c]", "b") && fits(pool, bpe, "root ::= [^a-c] .", "\xC3\xA9\xF0\x9F\x98\x80"));
    check("broken characters", !fits(pool, bpe, "root ::= .", "\xC3") && !fits(pool, bpe, "root ::= . .", "\xC3z") && !fits(pool, bpe, "root ::= .", "\xC0\x80") && !fits(pool, bpe, "root ::= .", "\xED\xA0\x80"));
    check("? * +", fits(pool, bpe, "root ::= \"ab\"? \"c\"* \"d\"+", "abccd") && fits(pool, bpe, "root ::= \"ab\"? \"c\"* \"d\"+", "ddd") && !fits(pool, bpe, "root ::= \"ab\"? \"c\"* \"d\"+", "ababd") &&
                       !fits(pool, bpe, "root ::= \"ab\"? \"c\"* \"d\"+", "abc"));
    check("escapes", fits(pool, bpe, "root ::= \"caf\\xE9\\x41\"", "caf\xC3\xA9" "A") && fits(pool, bpe, "root ::= \"caf\xC3\xA9\"", "caf\xC3\xA9") && !fits(pool, bpe, "root ::= \"\\xE9\"", "\xE9"));
    check("spaces before ? * + {", fits(pool, bpe, "root ::= \"a\" ? [b-c] {2} # c\nb ::= \"d\"", "bc") && fits(pool, bpe, "root ::= (\"a\"\n+) \"b\" *", "aab"));
    check("on the next line", fits(pool, bpe, "root ::=\n  \"a\" b\nb ::= \"\"", "a"));
    const char *times[] = {"", "a", "aa", "aaa", "aaaa"};
    bool ok = true;
    for (int i = 0; i < 5; i++)
    {
        ok = ok && fits(pool, bpe, "root ::= \"a\"{3}", times[i]) == (i == 3) && fits(pool, bpe, "root ::= \"a\"{1,3}", times[i]) == (i >= 1 && i <= 3) && fits(pool, bpe, "root ::= \"a\"{2,}", times[i]) == (i >= 2) &&
             fits(pool, bpe, "root ::= \"a\"{0}", times[i]) == (i == 0) && fits(pool, bpe, "root ::= \"a\"{ 0 , 2 }", times[i]) == (i <= 2);
    }
    check("counts", ok);
    check("brackets which match", fits(pool, bpe, "root ::= \"(\" root \")\" | \"\"", "((()))") && !fits(pool, bpe, "root ::= \"(\" root \")\" | \"\"", "((())"));
    check("the same text in several ways", fits(pool, bpe, "root ::= a* b*\na ::= \"x\" | \"xx\"\nb ::= \"x\" | \"xy\"", "xxxxxxxxxxxxxxxxxxxxxy"));

    const char *good[] = {"{}", "{ }", "{\"a\":1}", "{\"a\": [1, -2.5e+3, {\"b\": null}, []], \"c\\n\\u00e9\": \"\xC3\xA9 \\\"x\\\"\"}"};
    const char *bad[] = {"", "{", "[]", "{a: 1}", "{\"a\": 01}", "{\"a\": 1,}", "{\"a\": \"\\x\"}", "{\"a\": \"b\nc\"}", "{\"a\": 1}}", "{\"a\": tru}"};
    ok = true;
    for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++)
    {
        ok = ok && fits(pool, bpe, JSON, good[i]);
    }
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
    {
        ok = ok && !fits(pool, bpe, JSON, bad[i]);
    }
    check("JSON", ok);
}

// Rules with far more ways to follow them than usual
static void test_limits(tensor_pool_t *pool)
{
    static char rules[1 << 17], text[4096];
    memset(text, 'a', sizeof(text));
    tensor_bpe_t *bpe = tensor_bpe_train(pool, text, sizeof(text), 264);
    check("nothing, in many ways", fits(pool, bpe, "root ::= (\"\" | \"\"){30} \"a\"", "a") && fits(pool, bpe, "root ::= ((\"a\"?){1000}){3}", "aaa") &&
                                       fails(pool, bpe, "root ::= ((\"a\"?){1000}){100}"));

    // The longest token is many bytes, and each byte has 1,000 ways to carry on
    int32_t longest = 0;
    uint32_t size = 0;
    for (int32_t i = 0; i < (int32_t)tensor_bpe_count(bpe); i++)
    {
        uint32_t n = 0;
        tensor_bpe_token(bpe, i, &n);
        longest = n > size ? i : longest;
        size = n > size ? n : size;
    }
    int n = snprintf(rules, sizeof(rules), "root ::= \"b\"");
    for (int i = 0; i < 1000; i++)
    {
        n += snprintf(rules + n, sizeof(rules) - (size_t)n, " | \"a\"{%u}", size);
    }
    size_t used = tensor_pool_used(pool);
    tensor_grammar_t *g = tensor_grammar_create(pool, bpe, -1, rules);
    check("a long token, in many ways", g != NULL && size >= 64 && tensor_grammar_allows(g, longest) && tensor_grammar_allows(g, 'b') && tensor_grammar_accept(g, longest) && tensor_grammar_can_end(g));
    tensor_pool_rewind(pool, used);

    // There are too many after an a, but b is still fine
    n = snprintf(rules, sizeof(rules), "root ::= \"b\" | \"a\" (\"c\"");
    for (int i = 0; i < 5000; i++)
    {
        n += snprintf(rules + n, sizeof(rules) - (size_t)n, " | \"c\"");
    }
    snprintf(rules + n, sizeof(rules) - (size_t)n, ")");
    g = tensor_grammar_create(pool, bpe, -1, rules);
    bool ok = g != NULL && !tensor_grammar_accept(g, 'a') && tensor_grammar_accept(g, 'b') && tensor_grammar_can_end(g);
    if (ok)
    {
        tensor_grammar_start(g);
        ok = !tensor_grammar_allows(g, 'a') && tensor_grammar_allows(g, 'b') && !tensor_grammar_accept(g, 'a') && tensor_grammar_accept(g, 'b');
    }
    check("too many ways", ok);
    tensor_pool_rewind(pool, used);
    n = snprintf(rules, sizeof(rules), "root ::= \"c\"");
    for (int i = 0; i < 5000; i++)
    {
        n += snprintf(rules + n, sizeof(rules) - (size_t)n, " | \"c\"");
    }
    check("too many ways to start", fails(pool, bpe, rules));
    tensor_pool_rewind(pool, used);
}

static void test_errors(tensor_pool_t *pool, tensor_bpe_t *bpe)
{
    const char *bad[] = {
        "", "a ::= \"b\"", "root ::= b", "root ::= \"a", "root ::= \"a\nb\"", "root ::= [a", "root ::= []", "root ::= [c-a]", "root ::= [\xC3\xA9]", "root ::= (\"a\"", "root ::= \"a\")",
        "root ::= \"\\q\"", "root ::= \"\\x4\"", "root \"a\"", "root ::= \"a\"\nroot ::= \"b\"", "root ::= *", "root ::= \"a\"{2", "root ::= \"a\"{3,2}", "root ::= \"a\"{1001}", "root ::= \"a\"{}", "::= \"a\"",
        "root ::= root \"a\" | \"b\"", "root ::= a\na ::= \"\" b\nb ::= \"c\"? a", "root ::= (\"a\"*)*", "root ::= \"\"+",
        "root ::= \"a\" root", "root ::= \"ok\" | \"a\" dead\ndead ::= \"b\" dead", "root ::= \"ok\"\ndead ::= \"b\" dead", "root ::=\nother ::= \"a\"",
    };
    bool ok = true;
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
    {
        if (!fails(pool, bpe, bad[i]))
        {
            printf("      no error for: %s\n", bad[i]);
            ok = false;
        }
    }
    check("errors", ok);
}

// Special tokens are never text, even when their names fit the rules
static void test_special(tensor_pool_t *pool)
{
    const char *tokens[] = {"<|start|>", "<|end|>", "a", "b", "ab"}, *pairs[] = {"a b"};
    tensor_gguf_t *file = tensor_gguf_create(pool);
    tensor_gguf_set_string(file, "tokenizer.ggml.model", "gpt2");
    tensor_gguf_set_string(file, "tokenizer.ggml.pre", "smollm");
    tensor_gguf_set_uint32(file, "tokenizer.ggml.eos_token_id", 1);
    tensor_gguf_set_strings(file, "tokenizer.ggml.tokens", tokens, 5);
    tensor_gguf_set_strings(file, "tokenizer.ggml.merges", pairs, 1);
    tensor_bpe_t *bpe = tensor_bpe_from_gguf(pool, file);
    for (int end = 1; end >= -1; end -= 2)
    {
        tensor_grammar_t *g = bpe ? tensor_grammar_create(pool, bpe, end, "root ::= .+") : NULL;
        bool ok = g != NULL;
        // Accept, and then the same once allows has looked at every token
        for (int i = 0; ok && i < 2; i++)
        {
            tensor_grammar_start(g);
            ok = (i == 0 || !tensor_grammar_allows(g, 0)) && !tensor_grammar_accept(g, 0) && !tensor_grammar_accept(g, 1);
            ok = ok && tensor_grammar_accept(g, 4);
            ok = ok && (i == 0 || (!tensor_grammar_allows(g, 0) && tensor_grammar_allows(g, 1) == (end == 1))) && !tensor_grammar_accept(g, 0) && tensor_grammar_accept(g, 1) == (end == 1);
        }
        check(end == 1 ? "special tokens: only the end, once the text is complete" : "special tokens: with no end", ok);
    }
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create((size_t)512 << 20);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);

    // Some tokens which are common in JSON, and the parts of characters which aren't ASCII
    char text[8192] = "";
    for (int i = 0; i < 40; i++)
    {
        strcat(text, "{\"a\": [1, 22, true], \"b\": {}}, \"c\": \"x\xC3\xA9\xC3\xA9\", null}}]] \"\": -0.5e10 the then there\n");
    }
    tensor_bpe_t *bpe = tensor_bpe_train(pool, text, strlen(text), 330);
    test_rules(pool, bpe);
    test_special(pool);
    test_errors(pool, bpe);
    test_limits(pool);
    const size_t used = tensor_pool_used(pool);
    bool ok = bpe != NULL;
    for (int i = 0; ok && i < 8; i++)
    {
        ok = agrees(pool, rng, bpe, JSON) && agrees(pool, rng, bpe, "root ::= (. | \"the\" [a-z]*)* \"!\"") && agrees(pool, rng, bpe, "root ::= \"(\" root \")\" | [0-9]{1,3}");
        tensor_pool_rewind(pool, used);
    }
    check("tokens, against reading each byte", ok);

    // Only ends where the rules do, even with a network which knows nothing
    nn_t *net = nn_create(pool, rng);
    nn_tokens(net, tensor_bpe_count(bpe), 16, 64);
    nn_transformer(net, 16, 2);
    nn_linear(net, 16, tensor_bpe_count(bpe));
    const int32_t end = 0;
    tensor_grammar_t *g = tensor_grammar_create(pool, bpe, end, "root ::= [a-z]{3,8} \", \" (\"yes\" | \"no\") \".\"");
    for (int i = 0; ok && i < 50; i++)
    {
        const size_t before = tensor_pool_used(pool);
        int32_t tokens[64] = {'a'};
        tensor_pick_t pick = tensor_grammar_pick(g, (tensor_pick_t){.temperature = i % 2 ? 1 : 0});
        uint32_t n = nn_generate(pool, net, NULL, tokens, 1, 64, end, &pick);
        char *written = n > 1 ? tensor_bpe_decode(pool, bpe, tokens + 1, n - 1) : NULL;
        ok = written != NULL && n < 64 && tensor_grammar_can_end(g) && fits(pool, bpe, "root ::= [a-z]{3,8} \", \" (\"yes\" | \"no\") \".\"", written);
        tensor_pool_rewind(pool, before);
    }
    check("generate", ok);
    check("a token which doesn't fit", !tensor_grammar_accept(g, 'x') && tensor_grammar_can_end(g) && !tensor_grammar_allows(g, -1) && !tensor_grammar_allows(g, 1 << 20) && tensor_grammar_allows(g, end));

    tensor_pool_destroy(pool);
    return failures > 0;
}
