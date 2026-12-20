#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <tensor/gguf.h>
#include <tensor/tensor.h>
#include "llama.h"

///////////////////////////////////////////////////////////////////////////////
// WHERE EACH WEIGHT GOES
//
// The names in the file are the ones llama.cpp uses, with "blk.0." in front for the first
// block, "blk.1." for the second, and so on. There are no biases.

typedef struct
{
    const char *theirs, *ours;
} llama_name_t;

static const llama_name_t block_names[] = {
    {"attn_norm.weight", "norm1.scale"},
    {"attn_q.weight", "query"},
    {"attn_k.weight", "key"},
    {"attn_v.weight", "value"},
    {"attn_output.weight", "mix"},
    {"ffn_norm.weight", "norm2.scale"},
    {"ffn_up.weight", "think1.weight"},
    {"ffn_gate.weight", "gate"},
    {"ffn_down.weight", "think2.weight"},
};

// Copy one weight from the file into a layer. Their matrices are [out, in], and ours
// [in, out], except for the table of tokens. work is a pool with room to unpack it.
static bool copy(tensor_pool_t *work, tensor_gguf_t *file, const char *prefix, const char *theirs, nn_t *net, uint32_t layer, const char *ours)
{
    char name[64];
    snprintf(name, sizeof(name), "%s%s", prefix, theirs);
    const size_t used = tensor_pool_used(work);
    tensor_t *from = tensor_gguf_get(file, name), *to = nn_find(net, layer, ours);
    if (from != NULL && tensor_dtype(from) != TENSOR_FLOAT32)
    {
        from = tensor_unpack(work, from);
    }
    const bool turn = layer > 0 && to != NULL && tensor_ndims(to) == 2;
    bool ok = from != NULL && to != NULL && tensor_ndims(from) == tensor_ndims(to);
    for (uint8_t i = 0; ok && i < tensor_ndims(to); i++)
    {
        ok = tensor_dim(from, i) == tensor_dim(to, turn ? 1 - i : i);
    }
    if (!ok)
    {
        fprintf(stderr, "llama: %s is missing, or isn't the right shape\n", name);
        return false;
    }
    const float *x = tensor_data(from);
    float *y = tensor_data(to);
    if (turn)
    {
        const uint32_t in = tensor_dim(to, 0), out = tensor_dim(to, 1);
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
        memcpy(y, x, tensor_nelems(to) * sizeof(float));
    }
    tensor_pool_rewind(work, used);
    return true;
}

static nn_t *create(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_pool_t *work, tensor_gguf_t *file, uint32_t length)
{
    const char *architecture = tensor_gguf_get_string(file, "general.architecture");
    uint32_t blocks = 0, longest = 0;
    nn_transformer_t about = {.options = NN_THINK_GATE};
    tensor_t *tokens = tensor_gguf_get(file, "token_embd.weight");
    if (architecture == NULL || strcmp(architecture, "llama") != 0 || tokens == NULL || tensor_ndims(tokens) != 2 ||
        !tensor_gguf_get_uint32(file, "llama.block_count", &blocks) ||
        !tensor_gguf_get_uint32(file, "llama.context_length", &longest) ||
        !tensor_gguf_get_uint32(file, "llama.embedding_length", &about.width) ||
        !tensor_gguf_get_uint32(file, "llama.feed_forward_length", &about.think) ||
        !tensor_gguf_get_uint32(file, "llama.attention.head_count", &about.heads) ||
        !tensor_gguf_get_uint32(file, "llama.attention.head_count_kv", &about.shared) ||
        !tensor_gguf_get_float32(file, "llama.rope.freq_base", &about.turns) ||
        !tensor_gguf_get_float32(file, "llama.attention.layer_norm_rms_epsilon", &about.rms))
    {
        fprintf(stderr, "llama: the file isn't a network of this kind\n");
        return NULL;
    }
    if (blocks > NN_MAX_LAYERS - 3)
    {
        fprintf(stderr, "llama: there are more than %d blocks\n", NN_MAX_LAYERS - 3);
        return NULL;
    }
    if (tensor_gguf_get(file, "output.weight") != NULL)
    {
        fprintf(stderr, "llama: only networks which use one table for reading and for scores are supported\n");
        return NULL;
    }
    nn_t *net = nn_create(pool, rng);
    nn_tokens_only(net, tensor_dim(tokens, 0), about.width, length < longest ? length : longest);
    for (uint32_t i = 0; i < blocks; i++)
    {
        nn_transformer_as(net, &about);
    }
    nn_rmsnorm(net, about.width, about.rms);
    nn_scores(net);

    bool ok = copy(work, file, "", "token_embd.weight", net, 0, "weight");
    for (uint32_t i = 0; i < blocks; i++)
    {
        char prefix[32];
        snprintf(prefix, sizeof(prefix), "blk.%u.", i);
        for (size_t j = 0; ok && j < sizeof(block_names) / sizeof(block_names[0]); j++)
        {
            ok = copy(work, file, prefix, block_names[j].theirs, net, 1 + i, block_names[j].ours);
        }
    }
    return ok && copy(work, file, "", "output_norm.weight", net, 1 + blocks, "scale") ? net : NULL;
}

nn_t *llama_load(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, uint32_t length, tensor_bpe_t **bpe)
{
    struct stat info;
    if (stat(path, &info) != 0)
    {
        fprintf(stderr, "llama: can't find %s\n", path);
        return NULL;
    }

    // Room for the file, and to unpack the largest weight in it. It's only needed until
    // everything has been copied.
    tensor_pool_t *work = tensor_pool_create((size_t)info.st_size + (size_t)256 * 1024 * 1024);
    tensor_gguf_t *file = work ? tensor_gguf_read(work, path) : NULL;
    nn_t *net = file ? create(pool, rng, work, file, length) : NULL;
    *bpe = net ? tensor_bpe_from_gguf(pool, file) : NULL;
    if (*bpe != NULL && tensor_bpe_count(*bpe) != tensor_dim(nn_find(net, 0, "weight"), 0))
    {
        fprintf(stderr, "llama: the network and the tokenizer have different numbers of tokens\n");
        *bpe = NULL;
    }
    tensor_pool_destroy(work);
    return *bpe ? net : NULL;
}
