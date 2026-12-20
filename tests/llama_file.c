// Checks that a network built like Llama is loaded correctly from a GGUF file. It's a
// tiny one, with random weights, which is written with the names and the shapes which
// llama.cpp uses. tests/gpt.c checks the network itself against plain loops.

#include <stdio.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../examples/evaluation/llama.h"

#define PATH "llama_test.gguf"
#define TOKENS 14
#define WIDTH 16
#define BLOCKS 2
#define LENGTH 12

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

typedef enum
{
    NONE,
    GPT2,         // Another kind of network
    NO_HEADS,     // A missing number
    NO_GATE,      // A missing weight
    WRONG_SHAPE,  // Of the keys, as if they weren't shared
    OTHER_SCORES, // A table of its own for the scores
    NO_TOKENIZER,
    FEWER_TOKENS, // In the tokenizer than in the network
} damage_t;

static nn_t *build(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *net = nn_create(pool, rng);
    nn_tokens_only(net, TOKENS, WIDTH, LENGTH);
    for (int i = 0; i < BLOCKS; i++)
    {
        nn_transformer_as(net, &(nn_transformer_t){.width = WIDTH, .heads = 4, .shared = 2, .think = 24, .turns = 500, .rms = 1e-4f, .options = NN_THINK_GATE});
    }
    nn_rmsnorm(net, WIDTH, 1e-4f);
    nn_scores(net);
    return net;
}

// Add one weight. Matrices are the other way around, and in 16 bits, as in real files.
static void add(tensor_pool_t *pool, tensor_gguf_t *file, const char *name, tensor_t *t, bool turn)
{
    const bool matrix = tensor_ndims(t) == 2;
    t = matrix && turn ? tensor_transpose(pool, t, 0, 1) : t;
    tensor_gguf_add(file, name, matrix ? tensor_pack(pool, t, TENSOR_FLOAT16) : t);
}

static bool make(tensor_pool_t *pool, nn_t *net, damage_t damage)
{
    static const char *const names[][2] = {
        {"attn_norm.weight", "norm1.scale"}, {"attn_q.weight", "query"}, {"attn_k.weight", "key"}, {"attn_v.weight", "value"}, {"attn_output.weight", "mix"},
        {"ffn_norm.weight", "norm2.scale"}, {"ffn_up.weight", "think1.weight"}, {"ffn_gate.weight", "gate"}, {"ffn_down.weight", "think2.weight"},
    };
    tensor_gguf_t *file = tensor_gguf_create(pool);
    tensor_gguf_set_string(file, "general.architecture", damage == GPT2 ? "gpt2" : "llama");
    tensor_gguf_set_uint32(file, "llama.block_count", BLOCKS);
    tensor_gguf_set_uint32(file, "llama.context_length", LENGTH);
    tensor_gguf_set_uint32(file, "llama.embedding_length", WIDTH);
    tensor_gguf_set_uint32(file, "llama.feed_forward_length", 24);
    if (damage != NO_HEADS)
    {
        tensor_gguf_set_uint32(file, "llama.attention.head_count", 4);
    }
    tensor_gguf_set_uint32(file, "llama.attention.head_count_kv", 2);
    tensor_gguf_set_float32(file, "llama.rope.freq_base", 500);
    tensor_gguf_set_float32(file, "llama.attention.layer_norm_rms_epsilon", 1e-4f);

    add(pool, file, "token_embd.weight", nn_find(net, 0, "weight"), false);
    add(pool, file, "output_norm.weight", nn_find(net, BLOCKS + 1, "scale"), false);
    for (uint32_t i = 0; i < BLOCKS; i++)
    {
        for (size_t j = 0; j < sizeof(names) / sizeof(names[0]); j++)
        {
            char name[64];
            snprintf(name, sizeof(name), "blk.%u.%s", i, names[j][0]);
            const bool last = i == BLOCKS - 1;
            if (last && damage == NO_GATE && strcmp(names[j][1], "gate") == 0)
            {
                continue;
            }
            const bool wrong = last && damage == WRONG_SHAPE && strcmp(names[j][1], "key") == 0;
            add(pool, file, name, nn_find(net, 1 + i, wrong ? "query" : names[j][1]), true);
        }
    }
    if (damage == OTHER_SCORES)
    {
        add(pool, file, "output.weight", nn_find(net, 0, "weight"), false);
    }
    if (damage != NO_TOKENIZER)
    {
        const char *tokens[TOKENS] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "!", "1", "2", "e", "h", "t", "\xc4\xa0", "he", "\xc4\xa0t", "\xc4\xa0the", "\xc4\xa0\xc4\xa0"};
        const char *pairs[] = {"h e", "\xc4\xa0 t", "\xc4\xa0t he", "\xc4\xa0 \xc4\xa0"};
        tensor_gguf_set_string(file, "tokenizer.ggml.model", "gpt2");
        tensor_gguf_set_string(file, "tokenizer.ggml.pre", "smollm");
        tensor_gguf_set_uint32(file, "tokenizer.ggml.eos_token_id", 2);
        tensor_gguf_set_strings(file, "tokenizer.ggml.tokens", tokens, TOKENS - (damage == FEWER_TOKENS));
        tensor_gguf_set_strings(file, "tokenizer.ggml.merges", pairs, 4 - (damage == FEWER_TOKENS));
    }
    return tensor_gguf_write(file, PATH);
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(8 << 20);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 3);
    nn_t *net = build(pool, rng);
    const size_t start = tensor_pool_used(pool);

    tensor_bpe_t *bpe = NULL;
    nn_t *loaded = make(pool, net, NONE) ? llama_load(pool, rng, PATH, 1000, &bpe) : NULL;
    check("loads", loaded != NULL && tensor_bpe_count(bpe) == TOKENS && tensor_bpe_end(bpe) == 2);

    // As long as the network can read
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){1, LENGTH, 0}, (int32_t[]){1, 10, 4, 5, 12, 13, 3, 2, 1, 0, 6, 7});
    tensor_t *want = nn_forward(pool, net, x), *got = nn_forward(pool, loaded, x);
    float worst = want && got ? 0 : 1;
    for (uint32_t i = 0; want && got && i < tensor_nelems(want); i++)
    {
        const float d = tensor_data(want)[i] - tensor_data(got)[i];
        worst = d > worst ? d : -d > worst ? -d : worst;
    }
    check("the same scores, apart from rounding to 16 bits", worst < 0.02f);

    loaded = llama_load(pool, rng, PATH, 5, &bpe);
    tensor_t *five = tensor_create_int32(pool, (uint32_t[]){1, 5, 0}, NULL), *six = tensor_create_int32(pool, (uint32_t[]){1, 6, 0}, NULL);
    check("a shorter length", loaded != NULL && nn_forward(pool, loaded, five) != NULL && nn_forward(pool, loaded, six) == NULL);

    static const char *const names[] = {
        [GPT2] = "another kind of network", [NO_HEADS] = "a missing number", [NO_GATE] = "a missing weight", [WRONG_SHAPE] = "a weight of the wrong shape",
        [OTHER_SCORES] = "another table for the scores", [NO_TOKENIZER] = "no tokenizer", [FEWER_TOKENS] = "fewer tokens in the tokenizer",
    };
    for (damage_t damage = GPT2; damage <= FEWER_TOKENS; damage++)
    {
        tensor_pool_rewind(pool, start);
        check(names[damage], make(pool, net, damage) && llama_load(pool, rng, PATH, LENGTH, &bpe) == NULL);
    }
    remove(PATH);
    check("no file", llama_load(pool, rng, PATH, LENGTH, &bpe) == NULL);
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
