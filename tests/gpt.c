// Checks the layers of a GPT, nn_tokens, nn_transformer and nn_layernorm,
// against the same formulas written as plain loops. The weights are read back
// from a saved file. Also checks nn_generate.

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>

#define PATH "gpt_test.gguf"
#define TOKENS 5
#define WIDTH 6
#define HEADS 2
#define LENGTH 7
#define EACH (WIDTH / HEADS)

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

// Whether to build the network as GPT-2 is: biases in the attention, gelu, and an
// output which shares the table of tokens
static bool gpt2 = false;

static nn_t *build(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *net = nn_create(pool, rng);
    nn_tokens(net, TOKENS, WIDTH, LENGTH);
    if (gpt2)
    {
        nn_transformer_with(net, WIDTH, HEADS, NN_ATTENTION_BIAS | NN_THINK_GELU);
        nn_layernorm(net, WIDTH);
        nn_scores(net);
        return net;
    }
    nn_transformer(net, WIDTH, HEADS);
    nn_layernorm(net, WIDTH);
    nn_linear(net, WIDTH, TOKENS);
    return net;
}

// Every weight, by its name in the file, and how many values it has
static const struct
{
    const char *name;
    int size;
    bool decays;
    enum { BOTH, PLAIN, GPT2 } in; // Which networks have it
} weights[] = {
    {"layer.0.weight", TOKENS * WIDTH, true, BOTH},
    {"layer.0.positions", LENGTH * WIDTH, true, BOTH},
    {"layer.1.norm1.scale", WIDTH, false, BOTH},
    {"layer.1.norm1.shift", WIDTH, false, BOTH},
    {"layer.1.query", WIDTH * WIDTH, true, BOTH},
    {"layer.1.key", WIDTH * WIDTH, true, BOTH},
    {"layer.1.value", WIDTH * WIDTH, true, BOTH},
    {"layer.1.mix", WIDTH * WIDTH, true, BOTH},
    {"layer.1.norm2.scale", WIDTH, false, BOTH},
    {"layer.1.norm2.shift", WIDTH, false, BOTH},
    {"layer.1.think1.weight", WIDTH * 4 * WIDTH, true, BOTH},
    {"layer.1.think1.bias", 4 * WIDTH, false, BOTH},
    {"layer.1.think2.weight", 4 * WIDTH * WIDTH, true, BOTH},
    {"layer.1.think2.bias", WIDTH, false, BOTH},
    {"layer.2.scale", WIDTH, false, BOTH},
    {"layer.2.shift", WIDTH, false, BOTH},
    {"layer.3.weight", WIDTH * TOKENS, true, PLAIN},
    {"layer.3.bias", TOKENS, false, PLAIN},
    {"layer.1.query.bias", WIDTH, false, GPT2},
    {"layer.1.key.bias", WIDTH, false, GPT2},
    {"layer.1.value.bias", WIDTH, false, GPT2},
    {"layer.1.mix.bias", WIDTH, false, GPT2},
};
#define WEIGHTS (sizeof(weights) / sizeof(weights[0]))

static bool has(size_t i)
{
    return weights[i].in == BOTH || weights[i].in == (gpt2 ? GPT2 : PLAIN);
}

static const float *saved(tensor_gguf_t *file, const char *name)
{
    tensor_t *t = file ? tensor_gguf_get(file, name) : NULL;
    if (t == NULL)
    {
        printf("     %s is missing\n", name);
        failures++;
        static const float none[4 * WIDTH * WIDTH];
        return none;
    }
    return tensor_data(t);
}

// How many values differ between two saved files, in one of the weights
static int changed(tensor_gguf_t *a, tensor_gguf_t *b, size_t i)
{
    const float *x = saved(a, weights[i].name), *y = saved(b, weights[i].name);
    int n = 0;
    for (int k = 0; k < weights[i].size; k++)
    {
        n += x[k] != y[k];
    }
    return n;
}

///////////////////////////////////////////////////////////////////////////////
// THE FORMULAS, FOR ONE SEQUENCE OF TOKENS

// out = x . w + b, where b can be NULL
static void sum(int in, int out, const float *x, const float *w, const float *b, float *y)
{
    for (int j = 0; j < out; j++)
    {
        y[j] = b ? b[j] : 0;
        for (int i = 0; i < in; i++)
        {
            y[j] += x[i] * w[i * out + j];
        }
    }
}

static void norm(const float x[WIDTH], const float *scale, const float *shift, float y[WIDTH])
{
    float mean = 0, variance = 0;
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
        y[i] = (x[i] - mean) / sqrtf(variance + 1e-5f) * scale[i] + shift[i];
    }
}

static void expected(tensor_gguf_t *file, const int32_t *tokens, int n, float logits[LENGTH][TOKENS])
{
    const float *w[WEIGHTS];
    for (size_t i = 0; i < WEIGHTS; i++)
    {
        w[i] = has(i) ? saved(file, weights[i].name) : NULL;
    }
    float x[LENGTH][WIDTH], normal[WIDTH], q[LENGTH][WIDTH], k[LENGTH][WIDTH], v[LENGTH][WIDTH];
    for (int t = 0; t < n; t++)
    {
        for (int i = 0; i < WIDTH; i++)
        {
            x[t][i] = w[0][tokens[t] * WIDTH + i] + w[1][t * WIDTH + i];
        }
        norm(x[t], w[2], w[3], normal);
        sum(WIDTH, WIDTH, normal, w[4], w[18], q[t]);
        sum(WIDTH, WIDTH, normal, w[5], w[19], k[t]);
        sum(WIDTH, WIDTH, normal, w[6], w[20], v[t]);
    }
    for (int t = 0; t < n; t++)
    {
        float mixed[WIDTH] = {0}, found[WIDTH], h[4 * WIDTH], thought[WIDTH];
        for (int head = 0; head < HEADS; head++)
        {
            // Only positions up to t
            float shares[LENGTH], total = 0;
            for (int s = 0; s <= t; s++)
            {
                float score = 0;
                for (int i = head * EACH; i < (head + 1) * EACH; i++)
                {
                    score += q[t][i] * k[s][i];
                }
                total += shares[s] = expf(score / sqrtf(EACH));
            }
            for (int s = 0; s <= t; s++)
            {
                for (int i = head * EACH; i < (head + 1) * EACH; i++)
                {
                    mixed[i] += shares[s] / total * v[s][i];
                }
            }
        }
        sum(WIDTH, WIDTH, mixed, w[7], w[21], found);
        for (int i = 0; i < WIDTH; i++)
        {
            x[t][i] += found[i];
        }
        norm(x[t], w[8], w[9], normal);
        sum(WIDTH, 4 * WIDTH, normal, w[10], w[11], h);
        for (int i = 0; i < 4 * WIDTH; i++)
        {
            h[i] = !gpt2 ? (h[i] > 0 ? h[i] : 0) : 0.5f * h[i] * (1 + tanhf(0.797884561f * (h[i] + 0.044715f * h[i] * h[i] * h[i])));
        }
        sum(4 * WIDTH, WIDTH, h, w[12], w[13], thought);
        for (int i = 0; i < WIDTH; i++)
        {
            x[t][i] += thought[i];
        }
        norm(x[t], w[14], w[15], normal);
        if (!gpt2)
        {
            sum(WIDTH, TOKENS, normal, w[16], w[17], logits[t]);
            continue;
        }
        for (int token = 0; token < TOKENS; token++)
        {
            logits[t][token] = 0;
            for (int i = 0; i < WIDTH; i++)
            {
                logits[t][token] += normal[i] * w[0][token * WIDTH + i];
            }
        }
    }
}

///////////////////////////////////////////////////////////////////////////////
// TESTS

static tensor_t *loss(tensor_pool_t *pool, nn_t *net, tensor_t *x, tensor_t *y)
{
    tensor_t *logits = nn_forward_train(pool, net, x);
    return tensor_cross_entropy(pool, tensor_reshape(pool, logits, (uint32_t[]){tensor_nelems(x), TOKENS, 0}), y);
}

static void test_layers(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    int32_t tokens[2][LENGTH] = {{0, 3, 1, 4, 1, 2, 3}, {2, 2, 0, 1, 3, 4, 0}};
    int32_t next[2 * LENGTH] = {3, 1, 4, 1, 2, 3, 0, 2, 0, 1, 3, 4, 0, 2};
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){2, LENGTH, 0}, tokens[0]);
    tensor_t *y = tensor_create_int32(pool, (uint32_t[]){2 * LENGTH, 0}, next);
    nn_t *net = build(pool, rng);

    // Adam's first step moves every value which has a gradient, so a weight it
    // missed would show. It should clear the gradients too, so that a step of
    // plain gradient descent straight after it changes nothing. A few of the
    // values before the relu may have no gradient, if it's off at every position.
    tensor_gguf_t *before = nn_save(net, PATH) ? tensor_gguf_read(pool, PATH) : NULL;
    check("trains", tensor_backward(loss(pool, net, x, y)) && nn_adam(net, 0.05f) && nn_save(net, PATH));
    tensor_gguf_t *file = tensor_gguf_read(pool, PATH);
    nn_sgd(net, 1);
    tensor_gguf_t *cleared = nn_save(net, PATH) ? tensor_gguf_read(pool, PATH) : NULL;
    nn_weight_decay(net, 0.1f, 0.5f);
    tensor_gguf_t *decayed = nn_save(net, PATH) ? tensor_gguf_read(pool, PATH) : NULL;
    bool trained = true, kept = true, decay = true;
    for (size_t i = 0; i < WEIGHTS; i++)
    {
        if (!has(i))
        {
            continue;
        }
        trained = trained && changed(before, file, i) >= weights[i].size * 3 / 4;
        kept = kept && changed(file, cleared, i) == 0;
        decay = decay && (changed(cleared, decayed, i) > 0) == weights[i].decays;
    }
    check("every weight is trained", trained);
    check("every gradient is cleared", kept);
    check("weight decay leaves biases, scales and shifts alone", decay);

    tensor_t *logits = nn_forward(pool, net, x);
    bool ok = logits != NULL && tensor_ndims(logits) == 3 && tensor_dim(logits, 0) == 2 && tensor_dim(logits, 1) == LENGTH && tensor_dim(logits, 2) == TOKENS;
    for (int b = 0; ok && b < 2; b++)
    {
        float want[LENGTH][TOKENS];
        expected(decayed, tokens[b], LENGTH, want);
        for (int i = 0; ok && i < LENGTH * TOKENS; i++)
        {
            ok = fabsf(tensor_data(logits)[b * LENGTH * TOKENS + i] - want[i / TOKENS][i % TOKENS]) < 1e-4f;
        }
    }
    check("same as the formula", ok);

    // The first tokens by themselves give the same predictions
    tensor_t *start = nn_forward(pool, net, tensor_create_int32(pool, (uint32_t[]){1, 3, 0}, tokens[0]));
    ok = start != NULL;
    for (int i = 0; ok && i < 3 * TOKENS; i++)
    {
        ok = fabsf(tensor_data(start)[i] - tensor_data(logits)[i]) < 1e-5f;
    }
    check("never looks ahead", ok);

    nn_t *loaded = nn_load(pool, NULL, PATH);
    tensor_t *same = nn_forward(pool, loaded, x);
    check("save and load", same && logits && memcmp(tensor_data(same), tensor_data(logits), tensor_nelems(logits) * sizeof(float)) == 0);
    remove(PATH);

    // As many layers as GPT-2 small
    nn_t *deep = nn_create(pool, rng);
    nn_tokens(deep, TOKENS, WIDTH, LENGTH);
    for (int i = 0; i < 12; i++)
    {
        nn_transformer(deep, WIDTH, HEADS);
    }
    nn_layernorm(deep, WIDTH);
    nn_linear(deep, WIDTH, TOKENS);
    loaded = nn_save(deep, PATH) ? nn_load(pool, NULL, PATH) : NULL;
    logits = nn_forward(pool, deep, x), same = nn_forward(pool, loaded, x);
    check("save and load 12 blocks", same && logits && memcmp(tensor_data(same), tensor_data(logits), tensor_nelems(logits) * sizeof(float)) == 0);
    remove(PATH);
}

static void test_generate(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    // Learn to count: 0 1 2 3 4 0 1 2
    nn_t *net = build(pool, rng);
    int32_t count[LENGTH + 1];
    for (int i = 0; i <= LENGTH; i++)
    {
        count[i] = i % TOKENS;
    }
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){1, LENGTH, 0}, count);
    tensor_t *y = tensor_create_int32(pool, (uint32_t[]){LENGTH, 0}, count + 1);
    tensor_pool_t *step = tensor_pool_create(4 << 20);
    bool ok = true;
    for (int i = 0; ok && i < 200; i++)
    {
        tensor_pool_zero(step);
        ok = tensor_backward(loss(step, net, x, y)) && nn_adam(net, 0.01f);
    }
    tensor_pool_zero(step);
    int32_t tokens[LENGTH + 2] = {0, -7, -7, -7, -7, -7, -7, -7, -7};
    check("generate", ok && nn_generate(step, net, NULL, tokens, 1, LENGTH + 1, -1, NULL) == LENGTH + 1 && memcmp(tokens, count, sizeof(count)) == 0 && tokens[LENGTH + 1] == -7);
    int32_t some[LENGTH + 1] = {0, 1, -7, -7, -7, -7, -7, -7};
    check("generate: from several, to an end", nn_generate(step, net, NULL, some, 2, LENGTH + 1, 4, NULL) == 4 && some[2] == 2 && some[3] == 3 && some[4] == -7);
    // A pool with room for the last step, and a little more for the tokens
    size_t before = tensor_pool_used(step);
    tensor_t *last = nn_forward(step, net, x);
    tensor_sample(step, rng, tensor_reshape(step, last, (uint32_t[]){LENGTH, TOKENS, 0}), 1);
    tensor_pool_t *small = tensor_pool_create(tensor_pool_used(step) - before + 1024);
    tensor_pool_rewind(step, before);
    some[0] = 0;
    check("generate: frees each step", nn_generate(small, net, NULL, some, 1, LENGTH + 1, -1, &(tensor_pick_t){.temperature = 1}) == LENGTH + 1 && tensor_pool_used(small) == 0);
    tensor_pool_destroy(small);

    // With a memory it writes the same, though it reads each token only once. Use
    // a deeper network, and pick at random, so that small mistakes would show.
    nn_t *deep = nn_create(pool, rng);
    nn_tokens(deep, TOKENS, WIDTH, LENGTH);
    nn_transformer(deep, WIDTH, HEADS);
    nn_dropout(deep, 0.5f);
    nn_transformer(deep, WIDTH, 1);
    nn_layernorm(deep, WIDTH);
    nn_linear(deep, WIDTH, TOKENS);
    const char *path = PATH;
    ok = nn_save(deep, path);
    tensor_pool_zero(step);
    nn_memory_t *memory = NULL;
    nn_t *readers[2];
    for (int i = 0; i < 2; i++)
    {
        readers[i] = nn_load(pool, tensor_math_rand_generator_create(pool, 9), path);
    }
    remove(path);
    memory = nn_memory_create(pool, readers[1]);
    ok = ok && memory != NULL;
    size_t peaks[2] = {0};
    for (int i = 0; ok && i < 50; i++)
    {
        // Start again each time, with more or less in common with the last
        int32_t a[LENGTH + 1] = {0, i / 2 % TOKENS, i % TOKENS}, b[LENGTH + 1];
        memcpy(b, a, sizeof(a));
        uint32_t from = 1 + (uint32_t)i % 3;
        tensor_pool_zero(step);
        ok = nn_generate(step, readers[0], NULL, a, from, LENGTH + 1, -1, &(tensor_pick_t){.temperature = 1}) == LENGTH + 1;
        peaks[0] = tensor_pool_peak(step);
        tensor_pool_zero(step);
        ok = ok && nn_generate(step, readers[1], memory, b, from, LENGTH + 1, -1, &(tensor_pick_t){.temperature = 1}) == LENGTH + 1 && memcmp(a, b, sizeof(a)) == 0;
        peaks[1] = i == 0 ? tensor_pool_peak(step) : peaks[1];
    }
    check("generate: the same with a memory", ok);
    check("generate: a memory needs a smaller pool", peaks[1] < peaks[0]);
    check("generate: another network's memory", nn_generate(step, net, memory, some, 1, 4, -1, NULL) == 0);
    nn_dropout(readers[1], 0.5f);
    check("generate: a memory from before a layer was added", nn_generate(step, readers[1], memory, some, 1, 4, -1, NULL) == 0);
    check("a memory needs tokens", nn_memory_create(pool, NULL) == NULL);

    // Only training makes room for gradients
    tensor_pool_zero(step);
    tensor_t *out = nn_forward(step, net, x);
    size_t without = tensor_pool_used(step);
    bool none = out != NULL && tensor_grad(out) == NULL;
    tensor_pool_zero(step);
    out = nn_forward_train(step, net, x);
    check("gradients only when training", none && out != NULL && tensor_grad(out) != NULL && without < tensor_pool_used(step) * 2 / 3);
    tensor_pool_use_grad(step, false);
    check("gradients turned off", tensor_grad(nn_forward_train(step, net, x)) == NULL && !tensor_pool_use_grad(step, true));

    check("generate: nothing to add", nn_generate(step, net, NULL, count, 4, 4, -1, NULL) == 4 && count[4] == 4);

    // Mistakes
    for (uint32_t outputs = TOKENS - 1; outputs <= TOKENS + 1; outputs += 2)
    {
        nn_t *uneven = nn_create(pool, rng);
        nn_tokens(uneven, TOKENS, WIDTH, LENGTH);
        nn_linear(uneven, WIDTH, outputs);
        check("generate: the wrong number of outputs", nn_generate(step, uneven, NULL, some, 1, 4, -1, NULL) == 0);
    }
    check("generate: from nothing", nn_generate(step, net, NULL, some, 0, 4, -1, NULL) == 0);
    check("generate: too many", nn_generate(step, net, NULL, some, 1, LENGTH + 2, -1, NULL) == 0);
    tensor_pool_t *tiny = tensor_pool_create(2048);
    check("generate: pool is full", nn_generate(tiny, net, NULL, some, 1, 4, -1, NULL) == 0);
    tensor_pool_destroy(tiny);
    nn_t *other = nn_create(pool, rng);
    nn_linear(other, 1, TOKENS);
    check("generate: not a network for tokens", nn_generate(step, other, NULL, some, 1, 4, -1, NULL) == 0);
    tensor_pool_destroy(step);
}

static void test_mistakes(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *net = build(pool, rng);
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){1, 2, 0}, NULL);
    check("a good network", nn_forward(pool, net, x) != NULL);
    check("too many positions", nn_forward(pool, net, tensor_create_int32(pool, (uint32_t[]){1, LENGTH + 1, 0}, NULL)) == NULL);
    check("a token which isn't in the table", nn_forward(pool, net, tensor_create_int32(pool, (uint32_t[]){1, 1, 0}, (int32_t[]){TOKENS})) == NULL);
    check("tokens which aren't int32", nn_forward(pool, net, tensor_mat(pool, 1, 2, NULL)) == NULL);
    check("a step at a time", nn_forward_step(pool, net, x, &(nn_state_t){0}) == NULL);

    nn_t *uneven = nn_create(pool, rng);
    nn_tokens(uneven, TOKENS, WIDTH, LENGTH);
    nn_transformer(uneven, WIDTH, 4);
    check("heads which don't divide the width", nn_forward(pool, uneven, x) == NULL);
    nn_t *wide = nn_create(pool, rng);
    nn_tokens(wide, TOKENS, WIDTH, LENGTH);
    nn_transformer(wide, 2 * WIDTH, HEADS);
    check("a different width", nn_forward(pool, wide, x) == NULL);
    nn_t *flat = nn_create(pool, rng);
    nn_linear(flat, 2, WIDTH);
    nn_transformer(flat, WIDTH, HEADS);
    check("rows which aren't a sequence", nn_forward(pool, flat, tensor_mat(pool, 1, 2, NULL)) == NULL);
}

///////////////////////////////////////////////////////////////////////////////
// NEWER NETWORKS: shared heads, turned positions, rmsnorm and a gate

#define NEW_WIDTH 16
#define NEW_HEADS 4
#define NEW_SHARED 2
#define NEW_SIZE (NEW_WIDTH / NEW_HEADS)
#define NEW_THINK 10
#define NEW_BASE 50.0f

static float worst_difference(tensor_t *a, tensor_t *b);

static nn_t *build_new(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *net = nn_create(pool, rng);
    nn_tokens_only(net, TOKENS, NEW_WIDTH, LENGTH);
    for (int i = 0; i < 2; i++)
    {
        nn_transformer_as(net, &(nn_transformer_t){.width = NEW_WIDTH, .heads = NEW_HEADS, .shared = NEW_SHARED, .think = NEW_THINK, .turns = NEW_BASE, .rms = 1e-5f, .options = NN_THINK_GATE});
    }
    nn_rmsnorm(net, NEW_WIDTH, 1e-5f);
    nn_scores(net);
    return net;
}

static const float *weight(nn_t *net, uint32_t layer, const char *name)
{
    return tensor_data(nn_find(net, layer, name));
}

static void rms(const float x[NEW_WIDTH], const float *scale, float y[NEW_WIDTH])
{
    float squares = 0;
    for (int i = 0; i < NEW_WIDTH; i++)
    {
        squares += x[i] * x[i] / NEW_WIDTH;
    }
    for (int i = 0; i < NEW_WIDTH; i++)
    {
        y[i] = x[i] / sqrtf(squares + 1e-5f) * scale[i];
    }
}

// Turn each pair of one head by its angle at a position
static void turn(float x[NEW_SIZE], int position)
{
    for (int i = 0; i < NEW_SIZE; i += 2)
    {
        float angle = position / powf(NEW_BASE, (float)i / NEW_SIZE), a = x[i], b = x[i + 1];
        x[i] = a * cosf(angle) - b * sinf(angle);
        x[i + 1] = a * sinf(angle) + b * cosf(angle);
    }
}

static void expected_new(nn_t *net, const int32_t *tokens, float logits[LENGTH][TOKENS])
{
    enum { NARROW = NEW_SHARED * NEW_SIZE };
    float x[LENGTH][NEW_WIDTH], normal[NEW_WIDTH], q[LENGTH][NEW_WIDTH], k[LENGTH][NARROW], v[LENGTH][NARROW];
    const float *table = weight(net, 0, "weight");
    for (int t = 0; t < LENGTH; t++)
    {
        memcpy(x[t], table + tokens[t] * NEW_WIDTH, sizeof(x[t]));
    }
    for (uint32_t layer = 1; layer <= 2; layer++)
    {
        for (int t = 0; t < LENGTH; t++)
        {
            rms(x[t], weight(net, layer, "norm1.scale"), normal);
            sum(NEW_WIDTH, NEW_WIDTH, normal, weight(net, layer, "query"), NULL, q[t]);
            sum(NEW_WIDTH, NARROW, normal, weight(net, layer, "key"), NULL, k[t]);
            sum(NEW_WIDTH, NARROW, normal, weight(net, layer, "value"), NULL, v[t]);
            for (int head = 0; head < NEW_HEADS; head++)
            {
                turn(q[t] + head * NEW_SIZE, t);
            }
            for (int head = 0; head < NEW_SHARED; head++)
            {
                turn(k[t] + head * NEW_SIZE, t);
            }
        }
        for (int t = 0; t < LENGTH; t++)
        {
            float mixed[NEW_WIDTH] = {0}, found[NEW_WIDTH], h[NEW_THINK], gate[NEW_THINK], thought[NEW_WIDTH];
            for (int head = 0; head < NEW_HEADS; head++)
            {
                // Heads 0 and 1 share the first keys and values, and 2 and 3 the second
                const int from = head / (NEW_HEADS / NEW_SHARED) * NEW_SIZE, to = head * NEW_SIZE;
                float shares[LENGTH], total = 0;
                for (int s = 0; s <= t; s++)
                {
                    float score = 0;
                    for (int i = 0; i < NEW_SIZE; i++)
                    {
                        score += q[t][to + i] * k[s][from + i];
                    }
                    total += shares[s] = expf(score / sqrtf(NEW_SIZE));
                }
                for (int s = 0; s <= t; s++)
                {
                    for (int i = 0; i < NEW_SIZE; i++)
                    {
                        mixed[to + i] += shares[s] / total * v[s][from + i];
                    }
                }
            }
            sum(NEW_WIDTH, NEW_WIDTH, mixed, weight(net, layer, "mix"), NULL, found);
            for (int i = 0; i < NEW_WIDTH; i++)
            {
                x[t][i] += found[i];
            }
            rms(x[t], weight(net, layer, "norm2.scale"), normal);
            sum(NEW_WIDTH, NEW_THINK, normal, weight(net, layer, "think1.weight"), NULL, h);
            sum(NEW_WIDTH, NEW_THINK, normal, weight(net, layer, "gate"), NULL, gate);
            for (int i = 0; i < NEW_THINK; i++)
            {
                h[i] *= gate[i] / (1 + expf(-gate[i]));
            }
            sum(NEW_THINK, NEW_WIDTH, h, weight(net, layer, "think2.weight"), NULL, thought);
            for (int i = 0; i < NEW_WIDTH; i++)
            {
                x[t][i] += thought[i];
            }
        }
    }
    for (int t = 0; t < LENGTH; t++)
    {
        rms(x[t], weight(net, 3, "scale"), normal);
        for (int token = 0; token < TOKENS; token++)
        {
            logits[t][token] = 0;
            for (int i = 0; i < NEW_WIDTH; i++)
            {
                logits[t][token] += normal[i] * table[token * NEW_WIDTH + i];
            }
        }
    }
}

static void test_new(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    printf("Newer\n");
    int32_t tokens[2][LENGTH] = {{0, 3, 1, 4, 1, 2, 3}, {2, 2, 0, 1, 3, 4, 0}};
    int32_t next[2 * LENGTH] = {3, 1, 4, 1, 2, 3, 0, 2, 0, 1, 3, 4, 0, 2};
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){2, LENGTH, 0}, tokens[0]);
    tensor_t *y = tensor_create_int32(pool, (uint32_t[]){2 * LENGTH, 0}, next);
    nn_t *net = build_new(pool, rng);

    // Every weight has a gradient, and training learns the text
    float first = 0, last = 0;
    bool ok = true, every = true;
    static const char *const names[] = {"norm1.scale", "query", "key", "value", "mix", "norm2.scale", "think1.weight", "gate", "think2.weight"};
    tensor_pool_t *step = tensor_pool_create(8 << 20);
    for (int i = 0; ok && i < 300; i++)
    {
        tensor_pool_zero(step);
        tensor_t *error = loss(step, net, x, y);
        ok = tensor_backward(error);
        last = ok ? tensor_item(error) : 0;
        first = i == 0 ? last : first;
        for (uint32_t layer = 1; ok && i == 0 && layer <= 2; layer++)
        {
            for (size_t j = 0; j < sizeof(names) / sizeof(names[0]); j++)
            {
                tensor_t *t = nn_find(net, layer, names[j]);
                uint32_t moved = 0;
                for (uint32_t n = 0; t != NULL && n < tensor_nelems(t); n++)
                {
                    moved += tensor_grad(t)[n] != 0;
                }
                every = every && t != NULL && moved == tensor_nelems(t);
            }
        }
        ok = ok && nn_adam(net, 0.01f);
    }
    check("every weight has a gradient", every);
    check("trains", ok && first > 1 && last < 0.1f);

    tensor_t *logits = nn_forward(pool, net, x);
    ok = logits != NULL;
    for (int b = 0; ok && b < 2; b++)
    {
        float want[LENGTH][TOKENS];
        expected_new(net, tokens[b], want);
        for (int i = 0; ok && i < LENGTH * TOKENS; i++)
        {
            ok = fabsf(tensor_data(logits)[b * LENGTH * TOKENS + i] - want[i / TOKENS][i % TOKENS]) < 1e-3f;
        }
    }
    check("same as the formula", ok);

    ok = nn_save(net, PATH);
    nn_t *readers[2] = {nn_load(pool, tensor_math_rand_generator_create(pool, 9), PATH), nn_load(pool, tensor_math_rand_generator_create(pool, 9), PATH)};
    remove(PATH);
    tensor_t *same = nn_forward(pool, readers[0], x);
    check("save and load", ok && same && logits && memcmp(tensor_data(same), tensor_data(logits), tensor_nelems(logits) * sizeof(float)) == 0);

    // With a memory, the first token it reads isn't at position 0
    nn_memory_t *memory = nn_memory_create(pool, readers[1]);
    ok = memory != NULL;
    for (int i = 0; ok && i < 50; i++)
    {
        int32_t a[LENGTH + 1] = {0, i / 2 % TOKENS, i % TOKENS}, b[LENGTH + 1];
        memcpy(b, a, sizeof(a));
        const uint32_t from = 1 + (uint32_t)i % 3;
        tensor_pool_zero(step);
        const tensor_pick_t pick = {.temperature = 3};
        ok = nn_generate(step, readers[0], NULL, a, from, LENGTH + 1, -1, &pick) == LENGTH + 1 && nn_generate(step, readers[1], memory, b, from, LENGTH + 1, -1, &pick) == LENGTH + 1 && memcmp(a, b, sizeof(a)) == 0;
    }
    check("generate: the same with a memory", ok);

    // The value is narrower than the query, so what LoRA adds is too
    tensor_pool_t *frozen = tensor_pool_create(8 << 20);
    tensor_pool_use_grad(frozen, false);
    ok = nn_save(net, PATH);
    nn_t *lora = nn_load(frozen, rng, PATH), *other = nn_load(frozen, rng, PATH);
    remove(PATH);
    tensor_pool_zero(step);
    tensor_t *plain = nn_forward(step, lora, x);
    ok = ok && nn_lora(lora, 2) && tensor_dim(nn_find(lora, 1, "value.up"), 1) == NEW_SHARED * NEW_SIZE;
    tensor_t *added = nn_forward(step, lora, x);
    check("lora", ok && plain && added && memcmp(tensor_data(plain), tensor_data(added), tensor_nelems(plain) * sizeof(float)) == 0);
    ok = ok && tensor_backward(loss(step, lora, x, y)) && nn_adam(lora, 0.01f);
    tensor_t *trained = nn_forward(step, lora, x);
    check("lora: saved and loaded, with shared heads", ok && nn_lora_save(lora, PATH) && nn_lora_load(other, PATH) && worst_difference(trained, nn_forward(step, other, x)) == 0);
    remove(PATH);
    ok = ok && nn_lora_merge(lora);
    check("lora: merged", ok && worst_difference(trained, nn_forward(step, lora, x)) < 1e-4f && worst_difference(trained, plain) > 1e-4f);
    tensor_pool_destroy(frozen);
    tensor_pool_destroy(step);

    const struct
    {
        const char *name;
        nn_transformer_t about;
    } mistakes[] = {
        {"heads which can't be shared out", {.width = 16, .heads = 4, .shared = 3}},
        {"more keys than queries", {.width = 16, .heads = 4, .shared = 8}},
        {"turning heads of an odd size", {.width = 12, .heads = 4, .turns = 100}},
        {"negative turns", {.width = 16, .heads = 4, .turns = -1}},
        {"a negative epsilon", {.width = 16, .heads = 4, .rms = -1}},
        {"gelu and a gate", {.width = 16, .heads = 4, .options = NN_THINK_GATE | NN_THINK_GELU}},
        {"an option which doesn't exist", {.width = 16, .heads = 4, .options = 1u << 20}},
    };
    for (size_t i = 0; i < sizeof(mistakes) / sizeof(mistakes[0]); i++)
    {
        nn_t *wrong = nn_create(pool, rng);
        nn_tokens_only(wrong, TOKENS, mistakes[i].about.width, LENGTH);
        nn_transformer_as(wrong, &mistakes[i].about);
        check(mistakes[i].name, nn_forward(pool, wrong, x) == NULL);
    }
    nn_t *wrong = nn_create(pool, rng);
    nn_tokens_only(wrong, TOKENS, NEW_WIDTH, LENGTH);
    nn_rmsnorm(wrong, NEW_WIDTH, 0);
    check("rmsnorm without an epsilon", nn_forward(pool, wrong, x) == NULL);
}

// Networks which are only used: the weights are filled in by name, with no room
// for gradients
static void test_fill(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *from = build(pool, rng);
    size_t start = tensor_pool_used(pool);
    build(pool, rng);
    size_t with = tensor_pool_used(pool) - start;
    tensor_pool_use_grad(pool, false);
    nn_t *net = build(pool, rng);
    size_t without = tensor_pool_used(pool) - start - with;
    nn_t *loaded = nn_save(from, PATH) ? nn_load(pool, rng, PATH) : NULL;
    tensor_pool_use_grad(pool, true);
    check("fill: less memory", without < with);

    bool ok = true, zeros = true;
    for (size_t i = 0; i < WEIGHTS; i++)
    {
        const char *name = weights[i].name + strlen("layer.0.");
        uint32_t layer = (uint32_t)(weights[i].name[strlen("layer.")] - '0');
        tensor_t *a = nn_find(from, layer, name), *b = nn_find(net, layer, name);
        ok = ok && (a != NULL) == has(i) && (b != NULL) == has(i);
        if (ok && has(i))
        {
            // Only the scales start at one
            float first = strstr(name, "scale") != NULL ? 1 : 0;
            zeros = zeros && tensor_data(b)[0] == first && tensor_grad(b) == NULL;
            memcpy(tensor_data(b), tensor_data(a), (size_t)weights[i].size * sizeof(float));
        }
    }
    check("fill: every weight by name", ok && nn_find(net, 0, "nope") == NULL && nn_find(net, 9, "weight") == NULL && nn_find(NULL, 0, "weight") == NULL);
    check("fill: starts at zero", zeros);
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){1, 3, 0}, (int32_t[]){1, 4, 2});
    tensor_t *a = nn_forward(pool, from, x), *b = nn_forward(pool, net, x), *c = nn_forward(pool, loaded, x);
    check("fill: the same network", a && b && c && memcmp(tensor_data(a), tensor_data(b), tensor_nelems(a) * sizeof(float)) == 0 && memcmp(tensor_data(a), tensor_data(c), tensor_nelems(a) * sizeof(float)) == 0);
    check("fill: can't be trained", nn_forward_train(pool, net, x) == NULL && !nn_adam(net, 0.1f) && nn_forward_train(pool, loaded, x) == NULL);
    remove(PATH);
}

static void test_scores(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){1, 2, 0}, NULL);
    nn_t *none = nn_create(pool, rng);
    nn_linear(none, 2, 3);
    nn_scores(none);
    check("scores: without tokens", nn_forward(pool, none, tensor_mat(pool, 1, 2, NULL)) == NULL);
    nn_t *first = nn_create(pool, rng);
    nn_scores(first);
    check("scores: first", nn_forward(pool, first, x) == NULL);
    nn_t *wide = nn_create(pool, rng);
    nn_tokens(wide, TOKENS, WIDTH, LENGTH);
    nn_linear(wide, WIDTH, WIDTH + 1);
    nn_scores(wide);
    check("scores: another width", nn_forward(pool, wide, x) == NULL);
    nn_t *option = nn_create(pool, rng);
    nn_tokens(option, TOKENS, WIDTH, LENGTH);
    nn_transformer_with(option, WIDTH, HEADS, 1u << 20);
    check("an option which doesn't exist", nn_forward(pool, option, x) == NULL);

    // The table is packed too, and used for both
    nn_t *net = nn_create(pool, rng);
    nn_tokens(net, TOKENS, 32, LENGTH);
    nn_transformer_with(net, 32, 2, NN_ATTENTION_BIAS | NN_THINK_GELU);
    nn_scores(net);
    nn_t *small = nn_save_as(net, PATH, TENSOR_Q4) ? nn_load(pool, rng, PATH) : NULL;
    check("scores: the table keeps 8 bits", small != NULL && tensor_dtype(nn_find(small, 0, "weight")) == TENSOR_Q8 && tensor_dtype(nn_find(small, 1, "query")) == TENSOR_Q4);
    nn_t *packed = nn_save_as(net, PATH, TENSOR_Q8) ? nn_load(pool, rng, PATH) : NULL;
    tensor_t *a = nn_forward(pool, net, x), *b = nn_forward(pool, packed, x);
    bool ok = a && b && tensor_dtype(nn_find(packed, 0, "weight")) == TENSOR_Q8 && tensor_dtype(nn_find(packed, 1, "query")) == TENSOR_Q8;
    for (uint32_t i = 0; ok && i < tensor_nelems(a); i++)
    {
        ok = fabsf(tensor_data(a)[i] - tensor_data(b)[i]) < 0.05f;
    }
    check("scores: packed", ok);
    int32_t one[LENGTH] = {1, 2}, two[LENGTH] = {1, 2};
    nn_memory_t *memory = nn_memory_create(pool, packed);
    ok = ok && nn_generate(pool, packed, NULL, one, 2, LENGTH, -1, NULL) == LENGTH && nn_generate(pool, packed, memory, two, 2, LENGTH, -1, NULL) == LENGTH;
    check("scores: writing when packed", ok && memcmp(one, two, sizeof(one)) == 0);
    remove(PATH);
}

// The loss for a short text, which the network is trained to repeat
static float lora_step(tensor_pool_t *pool, nn_t *net, tensor_t *x, tensor_t *y)
{
    tensor_t *out = nn_forward_train(pool, net, x);
    tensor_t *loss = out ? tensor_cross_entropy(pool, tensor_reshape(pool, out, (uint32_t[]){LENGTH, TOKENS, 0}), y) : NULL;
    return tensor_backward(loss) && isfinite(nn_clip_grad(net, 1)) && nn_adam(net, 0.02f) ? tensor_item(loss) : NAN;
}

static float worst_difference(tensor_t *a, tensor_t *b)
{
    float worst = a != NULL && b != NULL ? 0 : NAN;
    for (uint32_t i = 0; a != NULL && b != NULL && i < tensor_nelems(a); i++)
    {
        float difference = fabsf(tensor_data(a)[i] - tensor_data(b)[i]);
        if (isnan(difference))
        {
            return NAN; // fmaxf would ignore it
        }
        worst = fmaxf(worst, difference);
    }
    return worst;
}

static void test_lora(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *from = build(pool, rng);
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){1, LENGTH, 0}, (int32_t[]){1, 4, 2, 0, 3, 3, 1});
    tensor_t *y = tensor_create_int32(pool, (uint32_t[]){LENGTH, 0}, (int32_t[]){4, 2, 0, 3, 3, 1, 2});
    check("lora: needs a network without gradients", !nn_lora(from, 2));
    nn_save(from, PATH);
    tensor_pool_use_grad(pool, false);
    tensor_math_rand_generator_t *used = tensor_math_rand_generator_create(pool, 7), *same_seed = tensor_math_rand_generator_create(pool, 7);
    nn_t *net = nn_load(pool, rng, PATH), *other = nn_load(pool, used, PATH);
    tensor_pool_use_grad(pool, true);
    tensor_t *before = nn_forward(pool, net, x);
    check("lora: nothing to merge or save", !nn_lora_merge(net) && !nn_lora_save(net, PATH));
    check("lora: changes nothing at first", !nn_lora(net, 0) && nn_lora(net, 2) && !nn_lora(net, 2) && worst_difference(before, nn_forward(pool, net, x)) == 0);

    float first = lora_step(pool, net, x, y), last = 0;
    for (int i = 0; i < 60; i++)
    {
        last = lora_step(pool, net, x, y);
    }
    nn_weight_decay(net, 0.1f, 0.1f);
    check("lora: learns", last < first * 0.8f);
    bool same = true;
    for (size_t i = 0; i < WEIGHTS; i++)
    {
        const char *name = weights[i].name + strlen("layer.0.");
        uint32_t layer = (uint32_t)(weights[i].name[strlen("layer.")] - '0');
        tensor_t *a = nn_find(from, layer, name), *b = nn_find(net, layer, name);
        same = same && (a == NULL) == (b == NULL) && (a == NULL || memcmp(tensor_data(a), tensor_data(b), tensor_nelems(a) * sizeof(float)) == 0);
    }
    check("lora: the network's own weights don't change", same);

    tensor_t *after = nn_forward(pool, net, x);
    check("lora: can't be saved as a whole network", !nn_save(net, PATH));
    check("lora: saved and loaded", nn_lora_save(net, PATH) && nn_load(pool, rng, PATH) == NULL && nn_lora_load(other, PATH) && worst_difference(after, nn_forward(pool, other, x)) == 0);
    check("lora: loading uses no random numbers", tensor_math_rand_uint64(used) == tensor_math_rand_uint64(same_seed));
    check("lora: into another network", !nn_lora_load(from, PATH) && !nn_lora_load(NULL, PATH));

    // One where the transformer didn't fit in its pool, so that it has no weights
    tensor_pool_t *small = tensor_pool_create(256 * 1024);
    tensor_pool_use_grad(small, false);
    nn_t *failed = nn_create(small, rng);
    nn_tokens(failed, TOKENS, WIDTH, LENGTH);
    while (tensor_pool_alloc(small, 16, NULL) != NULL)
    {
    }
    nn_transformer(failed, WIDTH, HEADS);
    check("lora: a network which failed to build", nn_find(failed, 0, "weight") != NULL && !nn_lora(failed, 2) && !nn_lora_load(failed, PATH));
    tensor_pool_destroy(small);
    check("lora: merged", nn_lora_merge(net) && nn_find(net, 1, "query.down") == NULL && worst_difference(after, nn_forward(pool, net, x)) < 1e-4f && worst_difference(before, after) > 0.01f);
    check("lora: saved after merging", nn_save(net, PATH) && worst_difference(after, nn_forward(pool, nn_load(pool, rng, PATH), x)) < 1e-4f);
    check("lora: from something else", !nn_lora_load(net, PATH) && !nn_lora_load(net, "nope"));
    remove(PATH);
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(32 << 20);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 5);
    for (int i = 0; i < 2; i++)
    {
        gpt2 = i == 1;
        printf("%s\n", gpt2 ? "As GPT-2" : "Plain");
        test_layers(pool, rng);
        test_generate(pool, rng);
        test_fill(pool, rng);
        test_lora(pool, rng);
    }
    test_scores(pool, rng);
    test_mistakes(pool, rng);
    test_new(pool, rng);
    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
