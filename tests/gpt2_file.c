// Checks that GPT-2's weights are loaded into the right places. It makes a tiny file
// like GPT-2's, with random weights, and works out the scores from what's in the file
// with plain loops. Every weight makes a difference to some score, so if one is in
// the wrong place, the network's scores aren't the same.

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/gguf.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../examples/gpt2/gpt2.h"

#define PATH "gpt2_file_test.gguf"
#define PACKED PATH ".packed-f16"
#define TOKENS 258 // Single bytes, one pair, and the end of a text
#define WIDTH 6
#define HEADS 2
#define LENGTH 5
#define BLOCKS 2

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

// What to get wrong in the file
typedef enum
{
    NOTHING,
    MANY_BLOCKS,
    SCALAR_TOKENS,
    MISSING,
    WRONG_SHAPE,
} damage_t;

///////////////////////////////////////////////////////////////////////////////
// THE FILE

// Each weight has the name and the shape it has in GPT-2's file. Matrices are
// [out, in].
typedef struct
{
    tensor_t *norm1, *norm1_bias, *qkv, *qkv_bias, *mix, *mix_bias;
    tensor_t *norm2, *norm2_bias, *up, *up_bias, *down, *down_bias;
} block_t;

typedef struct
{
    tensor_t *tokens, *positions, *norm, *norm_bias;
    block_t blocks[BLOCKS];
} weights_t;

static tensor_t *add(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_gguf_t *file, const char *name, uint32_t rows, uint32_t cols)
{
    tensor_t *t = tensor_randn(pool, rng, cols ? (uint32_t[]){rows, cols, 0} : (uint32_t[]){rows, 0}, 0.5f);

    // Store matrices as float16, as in the real one
    tensor_t *packed = cols ? tensor_pack(pool, t, TENSOR_FLOAT16) : t;
    tensor_gguf_add(file, name, packed);
    return cols ? tensor_unpack(pool, packed) : t;
}

// The tokens for single bytes are in an order of GPT-2's own, and those which can't
// be seen are written as other characters
static void add_tokenizer(tensor_gguf_t *file)
{
    static char bytes[256][3];
    const char *tokens[TOKENS], *pairs[] = {"h e"};
    int n = 0, hidden = 256;
    for (int seen = 1; seen >= 0; seen--)
    {
        for (int byte = 0; byte < 256; byte++)
        {
            if (((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174) != seen)
            {
                continue;
            }
            int c = seen ? byte : hidden++;
            if (c < 128)
            {
                bytes[n][0] = (char)c;
            }
            else
            {
                bytes[n][0] = (char)(0xc0 | c >> 6);
                bytes[n][1] = (char)(0x80 | (c & 0x3f));
            }
            tokens[n] = bytes[n];
            n++;
        }
    }
    tokens[256] = "he";
    tokens[257] = "<|endoftext|>";
    tensor_gguf_set_string(file, "tokenizer.ggml.model", "gpt2");
    tensor_gguf_set_string(file, "tokenizer.ggml.pre", "gpt-2");
    tensor_gguf_set_strings(file, "tokenizer.ggml.tokens", tokens, TOKENS);
    tensor_gguf_set_strings(file, "tokenizer.ggml.merges", pairs, 1);
}

static bool make(tensor_pool_t *pool, weights_t *w, damage_t damage, uint64_t seed)
{
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, seed);
    tensor_gguf_t *file = tensor_gguf_create(pool);
    tensor_gguf_set_string(file, "general.architecture", "gpt2");
    tensor_gguf_set_uint32(file, "gpt2.block_count", damage == MANY_BLOCKS ? UINT32_MAX : BLOCKS);
    tensor_gguf_set_uint32(file, "gpt2.embedding_length", WIDTH);
    tensor_gguf_set_uint32(file, "gpt2.attention.head_count", HEADS);
    tensor_gguf_set_uint32(file, "gpt2.context_length", LENGTH);
    add_tokenizer(file);
    if (damage == SCALAR_TOKENS)
    {
        tensor_gguf_add(file, "token_embd.weight", tensor_create(pool, (uint32_t[]){0}, (float[]){1}));
    }
    else
    {
        w->tokens = add(pool, rng, file, "token_embd.weight", TOKENS, WIDTH);
    }
    w->positions = add(pool, rng, file, "position_embd.weight", LENGTH, WIDTH);
    for (uint32_t i = 0; i < BLOCKS; i++)
    {
        block_t *b = &w->blocks[i];
        const struct
        {
            tensor_t **t;
            const char *name;
            uint32_t rows, cols;
        } all[] = {
            {&b->norm1, "attn_norm.weight", WIDTH, 0},
            {&b->norm1_bias, "attn_norm.bias", WIDTH, 0},
            {&b->qkv, "attn_qkv.weight", 3 * WIDTH, WIDTH},
            {&b->qkv_bias, "attn_qkv.bias", 3 * WIDTH, 0},
            {&b->mix, "attn_output.weight", WIDTH, WIDTH},
            {&b->mix_bias, "attn_output.bias", WIDTH, 0},
            {&b->norm2, "ffn_norm.weight", WIDTH, 0},
            {&b->norm2_bias, "ffn_norm.bias", WIDTH, 0},
            {&b->up, "ffn_up.weight", 4 * WIDTH, WIDTH},
            {&b->up_bias, "ffn_up.bias", 4 * WIDTH, 0},
            {&b->down, "ffn_down.weight", WIDTH, 4 * WIDTH},
            {&b->down_bias, "ffn_down.bias", WIDTH, 0},
        };
        for (size_t j = 0; j < sizeof(all) / sizeof(all[0]); j++)
        {
            char name[64];
            snprintf(name, sizeof(name), "blk.%u.%s", i, all[j].name);
            bool last = i == BLOCKS - 1 && all[j].t == &b->down;
            if (last && damage == MISSING)
            {
                continue;
            }
            *all[j].t = add(pool, rng, file, name, all[j].rows, all[j].cols + (last && damage == WRONG_SHAPE));
        }
    }
    w->norm = add(pool, rng, file, "output_norm.weight", WIDTH, 0);
    w->norm_bias = add(pool, rng, file, "output_norm.bias", WIDTH, 0);
    return tensor_gguf_write(file, PATH);
}

///////////////////////////////////////////////////////////////////////////////
// PLAIN LOOPS

// out = matrix [rows, cols] times x, plus the bias
static void multiply(tensor_t *matrix, tensor_t *bias, const double *x, double *out)
{
    uint32_t rows = tensor_dim(matrix, 0), cols = tensor_dim(matrix, 1);
    for (uint32_t i = 0; i < rows; i++)
    {
        out[i] = tensor_data(bias)[i];
        for (uint32_t j = 0; j < cols; j++)
        {
            out[i] += (double)tensor_data(matrix)[i * cols + j] * x[j];
        }
    }
}

static void normalise(tensor_t *scale, tensor_t *shift, const double *x, double *out)
{
    double mean = 0, variance = 0;
    for (int i = 0; i < WIDTH; i++)
    {
        mean += x[i] / WIDTH;
    }
    for (int i = 0; i < WIDTH; i++)
    {
        variance += (x[i] - mean) * (x[i] - mean) / WIDTH;
    }
    for (int i = 0; i < WIDTH; i++)
    {
        out[i] = (x[i] - mean) / sqrt(variance + 1e-5) * tensor_data(scale)[i] + tensor_data(shift)[i];
    }
}

static void run_block(const block_t *b, double x[LENGTH][WIDTH])
{
    const int size = WIDTH / HEADS;
    double qkv[LENGTH][3 * WIDTH], y[WIDTH], mixed[WIDTH], wide[4 * WIDTH];
    for (int n = 0; n < LENGTH; n++)
    {
        normalise(b->norm1, b->norm1_bias, x[n], y);
        multiply(b->qkv, b->qkv_bias, y, qkv[n]);
    }
    for (int n = 0; n < LENGTH; n++)
    {
        for (int h = 0; h < HEADS; h++)
        {
            // Compare this query with every key up to here
            double weight[LENGTH], sum = 0;
            for (int p = 0; p <= n; p++)
            {
                double score = 0;
                for (int i = h * size; i < (h + 1) * size; i++)
                {
                    score += qkv[n][i] * qkv[p][WIDTH + i];
                }
                weight[p] = exp(score / sqrt(size));
                sum += weight[p];
            }
            for (int i = h * size; i < (h + 1) * size; i++)
            {
                y[i] = 0;
                for (int p = 0; p <= n; p++)
                {
                    y[i] += weight[p] / sum * qkv[p][2 * WIDTH + i];
                }
            }
        }
        multiply(b->mix, b->mix_bias, y, mixed);
        for (int i = 0; i < WIDTH; i++)
        {
            x[n][i] += mixed[i];
        }
        normalise(b->norm2, b->norm2_bias, x[n], y);
        multiply(b->up, b->up_bias, y, wide);
        for (int i = 0; i < 4 * WIDTH; i++)
        {
            wide[i] *= 0.5 * (1 + tanh(sqrt(2 / 3.14159265358979) * (wide[i] + 0.044715 * wide[i] * wide[i] * wide[i])));
        }
        multiply(b->down, b->down_bias, wide, mixed);
        for (int i = 0; i < WIDTH; i++)
        {
            x[n][i] += mixed[i];
        }
    }
}

// The largest difference between the network's scores and these
static double difference(const weights_t *w, const int32_t *tokens, const float *scores)
{
    double x[LENGTH][WIDTH], y[WIDTH], worst = 0;
    for (int n = 0; n < LENGTH; n++)
    {
        for (int i = 0; i < WIDTH; i++)
        {
            x[n][i] = (double)tensor_data(w->tokens)[tokens[n] * WIDTH + i] + tensor_data(w->positions)[n * WIDTH + i];
        }
    }
    for (int i = 0; i < BLOCKS; i++)
    {
        run_block(&w->blocks[i], x);
    }
    for (int n = 0; n < LENGTH; n++)
    {
        normalise(w->norm, w->norm_bias, x[n], y);
        for (int t = 0; t < TOKENS; t++)
        {
            double score = 0;
            for (int i = 0; i < WIDTH; i++)
            {
                score += y[i] * tensor_data(w->tokens)[t * WIDTH + i];
            }
            worst = fmax(worst, fabs(score - scores[n * TOKENS + t]));
        }
    }
    return worst;
}

// Load it with float16 weights, and check it all, including that it has the scores of
// what's in w
static bool load_packed(tensor_pool_t *pool, const weights_t *w, const int32_t *tokens)
{
    tensor_bpe_t *bpe = NULL;
    nn_t *net = gpt2_load_packed(pool, NULL, PATH, TENSOR_FLOAT16, &bpe);
    tensor_t *table = net ? nn_find(net, 0, "weight") : NULL, *query = net ? nn_find(net, 1, "query") : NULL;
    if (table == NULL || query == NULL || tensor_dtype(table) != TENSOR_FLOAT16 || tensor_dtype(query) != TENSOR_FLOAT16)
    {
        return false;
    }
    tensor_t *scores = nn_forward(pool, net, tensor_create_int32(pool, (uint32_t[]){1, LENGTH, 0}, tokens));
    return tensor_bpe_count(bpe) == TOKENS && tensor_bpe_end(bpe) == TOKENS - 1 && scores != NULL && difference(w, tokens, tensor_data(scores)) < 1e-4;
}

static void test_packed(tensor_pool_t *pool, const int32_t *tokens)
{
    remove(PACKED);
    remove(PACKED ".tokens");
    weights_t w = {0};
    check("packed: makes a copy", make(pool, &w, NOTHING, 1) && load_packed(pool, &w, tokens));
    check("packed: a new original", make(pool, &w, NOTHING, 2) && load_packed(pool, &w, tokens));
    check("packed: only from the copy", remove(PATH) == 0 && load_packed(pool, &w, tokens));
    tensor_bpe_t *bpe = NULL;
    check("packed: the tokenizer is missing", remove(PACKED ".tokens") == 0 && gpt2_load_packed(pool, NULL, PATH, TENSOR_FLOAT16, &bpe) == NULL);
    check("packed: nothing else is left behind", remove(PACKED) == 0);
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(8 << 20);
    tensor_pool_use_grad(pool, false);
    weights_t w = {0};
    tensor_bpe_t *bpe = NULL;
    nn_t *net = make(pool, &w, NOTHING, 1) ? gpt2_load(pool, NULL, PATH, &bpe) : NULL;
    check("loads", net != NULL && tensor_bpe_count(bpe) == TOKENS && tensor_bpe_end(bpe) == TOKENS - 1);
    int32_t tokens[LENGTH] = {3, 256, 100, 3, 257};
    tensor_t *scores = nn_forward(pool, net, tensor_create_int32(pool, (uint32_t[]){1, LENGTH, 0}, tokens));
    double worst = scores ? difference(&w, tokens, tensor_data(scores)) : NAN;
    printf("     largest difference: %g\n", worst);
    check("the same scores as plain loops", worst < 1e-4);

    test_packed(pool, tokens);

    const char *names[] = {"", "too many blocks", "a table of tokens which isn't a matrix", "a missing weight", "a weight with the wrong shape"};
    for (int damage = MANY_BLOCKS; damage <= WRONG_SHAPE; damage++)
    {
        check(names[damage], make(pool, &w, (damage_t)damage, 1) && gpt2_load(pool, NULL, PATH, &bpe) == NULL && bpe == NULL);
    }
    check("no file", remove(PATH) == 0 && gpt2_load(pool, NULL, PATH, &bpe) == NULL);
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
