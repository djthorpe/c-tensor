#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <tensor/gguf.h>
#include <tensor/tensor.h>
#include "gpt2.h"

#define PATH_SIZE 1024

///////////////////////////////////////////////////////////////////////////////
// WHERE EACH WEIGHT GOES
//
// The names in the file are the ones llama.cpp uses, with "blk.0." in front for the
// first block, "blk.1." for the second, and so on.

typedef struct
{
    const char *theirs, *ours;
    bool turn; // Whether it has to be transposed
    int part;  // For the query, key and value, which are joined: which third
} gpt2_name_t;

static const gpt2_name_t block_names[] = {
    {"attn_norm.weight", "norm1.scale", false, -1},
    {"attn_norm.bias", "norm1.shift", false, -1},
    {"attn_qkv.weight", "query", true, 0},
    {"attn_qkv.weight", "key", true, 1},
    {"attn_qkv.weight", "value", true, 2},
    {"attn_qkv.bias", "query.bias", false, 0},
    {"attn_qkv.bias", "key.bias", false, 1},
    {"attn_qkv.bias", "value.bias", false, 2},
    {"attn_output.weight", "mix", true, -1},
    {"attn_output.bias", "mix.bias", false, -1},
    {"ffn_norm.weight", "norm2.scale", false, -1},
    {"ffn_norm.bias", "norm2.shift", false, -1},
    {"ffn_up.weight", "think1.weight", true, -1},
    {"ffn_up.bias", "think1.bias", false, -1},
    {"ffn_down.weight", "think2.weight", true, -1},
    {"ffn_down.bias", "think2.bias", false, -1},
};

// Copy one weight from the file into a layer. work is a pool with room to unpack it.
static bool copy(tensor_pool_t *work, tensor_gguf_t *file, const char *prefix, const gpt2_name_t *name, nn_t *net, uint32_t layer)
{
    char full[64];
    snprintf(full, sizeof(full), "%s%s", prefix, name->theirs);
    size_t used = tensor_pool_used(work);
    tensor_t *from = tensor_gguf_get(file, full), *to = nn_find(net, layer, name->ours);
    if (from != NULL && tensor_dtype(from) != TENSOR_FLOAT32)
    {
        from = tensor_unpack(work, from);
    }

    // A third of it has a third of the rows, or of the values if it's a bias
    uint32_t parts = name->part < 0 ? 1 : 3, n = to ? tensor_nelems(to) : 0;
    bool ok = from != NULL && to != NULL && tensor_ndims(from) == tensor_ndims(to) && tensor_nelems(from) / parts == n && tensor_nelems(from) % parts == 0;
    if (ok && tensor_ndims(to) == 2)
    {
        ok = tensor_dim(from, 1) == tensor_dim(to, name->turn ? 0 : 1);
    }
    if (!ok)
    {
        fprintf(stderr, "gpt2: %s is missing, or isn't the right shape\n", full);
        return false;
    }
    const float *x = tensor_data(from) + (name->part < 0 ? 0 : (size_t)name->part * n);
    float *y = tensor_data(to);
    if (name->turn)
    {
        // Theirs is [out, in], and ours is [in, out]
        uint32_t in = tensor_dim(to, 0), out = tensor_dim(to, 1);
        for (uint32_t o = 0; o < out; o++)
        {
            for (uint32_t i = 0; i < in; i++)
            {
                y[(size_t)i * out + o] = x[(size_t)o * in + i];
            }
        }
    }
    else
    {
        memcpy(y, x, n * sizeof(float));
    }
    tensor_pool_rewind(work, used);
    return true;
}

static nn_t *create(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_pool_t *work, tensor_gguf_t *file, bool scores)
{
    const char *architecture = tensor_gguf_get_string(file, "general.architecture");
    uint32_t blocks = 0, width = 0, heads = 0, length = 0;
    tensor_t *tokens = tensor_gguf_get(file, "token_embd.weight");
    if (architecture == NULL || strcmp(architecture, "gpt2") != 0 || tokens == NULL ||
        !tensor_gguf_get_uint32(file, "gpt2.block_count", &blocks) ||
        !tensor_gguf_get_uint32(file, "gpt2.embedding_length", &width) ||
        !tensor_gguf_get_uint32(file, "gpt2.attention.head_count", &heads) ||
        !tensor_gguf_get_uint32(file, "gpt2.context_length", &length))
    {
        fprintf(stderr, "gpt2: the file isn't GPT-2\n");
        return NULL;
    }
    if (tensor_ndims(tokens) != 2 || blocks > NN_MAX_LAYERS - 3)
    {
        fprintf(stderr, "gpt2: the table of tokens isn't a matrix, or there are more than %d blocks\n", NN_MAX_LAYERS - 3);
        return NULL;
    }

    // The same network as in books_gpt, only larger, with what GPT-2 does differently
    nn_t *net = nn_create(pool, rng);
    nn_tokens(net, tensor_dim(tokens, 0), width, length);
    for (uint32_t i = 0; i < blocks; i++)
    {
        nn_transformer_with(net, width, heads, NN_ATTENTION_BIAS | NN_THINK_GELU);
    }
    nn_layernorm(net, width);
    if (scores)
    {
        nn_scores(net);
    }

    bool ok = copy(work, file, "", &(gpt2_name_t){"token_embd.weight", "weight", false, -1}, net, 0) &&
              copy(work, file, "", &(gpt2_name_t){"position_embd.weight", "positions", false, -1}, net, 0);
    for (uint32_t i = 0; i < blocks; i++)
    {
        char prefix[32];
        snprintf(prefix, sizeof(prefix), "blk.%u.", i);
        for (size_t j = 0; ok && j < sizeof(block_names) / sizeof(block_names[0]); j++)
        {
            ok = copy(work, file, prefix, &block_names[j], net, 1 + i);
        }
    }
    ok = ok && copy(work, file, "", &(gpt2_name_t){"output_norm.weight", "scale", false, -1}, net, 1 + blocks) &&
         copy(work, file, "", &(gpt2_name_t){"output_norm.bias", "shift", false, -1}, net, 1 + blocks);
    return ok ? net : NULL;
}

static nn_t *load(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, tensor_bpe_t **bpe, bool scores)
{
    struct stat info;
    if (stat(path, &info) != 0)
    {
        fprintf(stderr, "gpt2: can't find %s\n", path);
        return NULL;
    }

    // Room for the file, and to unpack the largest weight in it. It's only needed
    // until everything has been copied.
    tensor_pool_t *work = tensor_pool_create((size_t)info.st_size + (size_t)256 * 1024 * 1024);
    tensor_gguf_t *file = work ? tensor_gguf_read(work, path) : NULL;
    nn_t *net = file ? create(pool, rng, work, file, scores) : NULL;
    *bpe = net ? tensor_bpe_from_gguf(pool, file) : NULL;
    tensor_pool_destroy(work);
    return *bpe ? net : NULL;
}

nn_t *gpt2_load(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, tensor_bpe_t **bpe)
{
    return load(pool, rng, path, bpe, true);
}

nn_t *gpt2_load_rows(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, tensor_bpe_t **bpe)
{
    return load(pool, rng, path, bpe, false);
}

///////////////////////////////////////////////////////////////////////////////
// PACKED COPIES

// Make the copies. Saving either gives it another name until it's complete, so an
// interrupted run doesn't leave half of one.
static bool pack(const char *path, tensor_dtype_t dtype, const char *weights, const char *tokens)
{
    tensor_pool_t *pool = tensor_pool_create((size_t)640 * 1024 * 1024);
    if (pool == NULL)
    {
        fprintf(stderr, "gpt2: out of memory\n");
        return false;
    }
    tensor_pool_use_grad(pool, false);
    tensor_bpe_t *bpe = NULL;
    nn_t *net = gpt2_load(pool, NULL, path, &bpe);
    bool ok = net != NULL && tensor_bpe_save(bpe, tokens) && nn_save_as(net, weights, dtype);
    tensor_pool_destroy(pool);
    return ok;
}

// Whether there's a copy, made after the original was put there. Without the original,
// any copy will do.
static bool is_current(const char *copy, const char *path)
{
    struct stat made, original;
    if (stat(copy, &made) != 0)
    {
        return false;
    }

    // Not the time it was modified, as a file which is moved or copied here can keep an
    // old one. If both are in the same second, it's safer to make the copy again.
    return stat(path, &original) != 0 || made.st_mtime > original.st_ctime;
}

nn_t *gpt2_load_packed(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, tensor_dtype_t dtype, tensor_bpe_t **bpe)
{
    const char *type = dtype == TENSOR_FLOAT16 ? "f16" : dtype == TENSOR_Q8 ? "q8" : "q4";
    char weights[PATH_SIZE], tokens[PATH_SIZE];

    // Each has its own tokenizer, so that a new original can't leave one with the
    // wrong tokens
    int a = snprintf(weights, sizeof(weights), "%s.packed-%s", path, type), b = snprintf(tokens, sizeof(tokens), "%s.packed-%s.tokens", path, type);
    if (a >= PATH_SIZE || b >= PATH_SIZE)
    {
        fprintf(stderr, "gpt2: the path is too long\n");
        return NULL;
    }
    if ((!is_current(weights, path) || !is_current(tokens, path)) && !pack(path, dtype, weights, tokens))
    {
        fprintf(stderr, "gpt2: can't make a packed copy of %s\n", path);
        return NULL;
    }
    *bpe = tensor_bpe_load(pool, tokens);
    return *bpe ? nn_load(pool, rng, weights) : NULL;
}
