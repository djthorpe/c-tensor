#include <stdio.h>
#include <math.h>
#include <string.h>
#include <tensor/nn.h>

///////////////////////////////////////////////////////////////////////////////
// TYPES

typedef enum
{
    NN_LINEAR,
    NN_TANH,
    NN_SIGMOID,
    NN_RELU,
    NN_GELU,
    NN_DROPOUT,
    NN_IMAGE,
    NN_CONV2D,
    NN_MAXPOOL2D,
    NN_FLATTEN,
    NN_EMBEDDING,
    NN_RNN,
    NN_GRU,
    NN_TOKENS,
    NN_TRANSFORMER,
    NN_LAYERNORM,
    NN_SCORES,
    NN_LAYER_TYPES,
} nn_layer_type_t;

// What each is called in a saved file
static const char *nn_layer_names[NN_LAYER_TYPES] = {
    [NN_LINEAR] = "linear",
    [NN_TANH] = "tanh",
    [NN_SIGMOID] = "sigmoid",
    [NN_RELU] = "relu",
    [NN_GELU] = "gelu",
    [NN_DROPOUT] = "dropout",
    [NN_IMAGE] = "image",
    [NN_CONV2D] = "conv2d",
    [NN_MAXPOOL2D] = "maxpool2d",
    [NN_FLATTEN] = "flatten",
    [NN_EMBEDDING] = "embedding",
    [NN_RNN] = "rnn",
    [NN_GRU] = "gru",
    [NN_TOKENS] = "tokens",
    [NN_TRANSFORMER] = "transformer",
    [NN_LAYERNORM] = "layernorm",
    [NN_SCORES] = "scores",
};

// The weights for one sum: x . w + h . u + b, and + x . down . up with nn_lora.
// Those a layer doesn't use are NULL.
typedef struct
{
    tensor_t *w; // From the input
    tensor_t *b; // Bias: all except NN_EMBEDDING and NN_TOKENS
    tensor_t *u; // From the memory: NN_RNN and NN_GRU
    tensor_t *down, *up; // Only the query and value of NN_TRANSFORMER
} nn_weights_t;

// For after tensor_layernorm: x * scale + shift
typedef struct
{
    tensor_t *scale, *shift;
} nn_norm_t;

// NN_TRANSFORMER: look at the other positions, then think about what was found
typedef struct
{
    nn_norm_t norm1;
    nn_weights_t query, key, value, mix; // [width, width]. The biases are optional.
    nn_norm_t norm2;
    nn_weights_t think1, think2;         // [width, 4 * width] and back again
    uint32_t heads;
    uint32_t options;
} nn_block_t;

typedef struct
{
    nn_layer_type_t type;
    nn_weights_t weights;
    tensor_t *positions; // NN_TOKENS only: [length, width]
    nn_block_t block;    // NN_TRANSFORMER only
    nn_norm_t norm;      // NN_LAYERNORM only
    nn_weights_t keep, reset; // NN_GRU only: its gates
    float p;          // NN_DROPOUT only
    uint32_t size;    // NN_MAXPOOL2D only
    uint32_t dims[3]; // NN_IMAGE only: rows, cols, channels
    uint32_t length;  // NN_EMBEDDING only
} nn_layer_t;

struct nn_instance
{
    tensor_pool_t *pool;
    tensor_math_rand_generator_t *rng;
    nn_layer_t layers[NN_MAX_LAYERS];
    uint32_t nlayers;

    // The output size of the last layer, which the next one's input must
    // match. Zero before the first. For an image, it's the number of channels,
    // and rows and cols are set too.
    uint32_t width;
    uint32_t rows, cols;

    // Set while loading: where the weights come from, in place of rng, and whether to
    // unpack them
    tensor_gguf_t *file;
    bool unpack;

    // Set when building fails
    bool failed;

    // Set if any of the weights are packed, or have no room for gradients. Either
    // way, it can't be trained.
    bool packed;
    bool frozen;

    // From nn_lora, or zero without it. Then only what it added is trained.
    uint32_t rank;
};

// The keys and values of one NN_TRANSFORMER, for every position read so far. Both
// are [heads, length, width / heads], of which the first few positions are used.
typedef struct
{
    float *keys, *values;
} nn_remembered_t;

struct nn_memory_instance
{
    nn_t *nn;
    uint32_t nlayers; // How many layers it has room for
    int32_t *tokens;  // What has been read
    uint32_t n;       // How many
    nn_remembered_t layers[NN_MAX_LAYERS];
};

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

static nn_layer_t *nn_add(nn_t *nn, nn_layer_type_t type)
{
    if (nn == NULL || nn->failed)
    {
        return NULL;
    }
    if (nn->nlayers == NN_MAX_LAYERS)
    {
        fprintf(stderr, "nn: too many layers\n");
        nn->failed = true;
        return NULL;
    }
    nn_layer_t *layer = &nn->layers[nn->nlayers++];
    layer->type = type;
    return layer;
}

// The name of something belonging to a layer: layer.0.weight
#define NN_NAME_SIZE 64
static const char *nn_name(char name[NN_NAME_SIZE], const char *prefix, uint32_t layer, const char *what)
{
    snprintf(name, NN_NAME_SIZE, "%slayer.%u.%s", prefix, layer, what);
    return name;
}

// Decide whether a weight can be packed into a type. Only matrices are: the rest
// are small, so there's little to gain. Positions are added to, not multiplied.
static bool nn_can_pack(const char *what, tensor_dtype_t dtype, const uint32_t *dims)
{
    bool matrix = dims[0] != 0 && dims[1] != 0 && dims[2] == 0 && strcmp(what, "positions") != 0;
    bool blocks = dtype == TENSOR_Q8 || dtype == TENSOR_Q4;
    return matrix && dtype != TENSOR_INT32 && (!blocks || dims[1] % TENSOR_BLOCK == 0);
}

// Whether there are gradients in the network's pool
static bool nn_has_grad(nn_t *nn)
{
    bool grad = tensor_pool_use_grad(nn->pool, false);
    tensor_pool_use_grad(nn->pool, grad);
    return grad;
}

// Make a parameter for the layer just added. Normally it starts with random
// values, or zeros if stddev is zero. While loading, it comes from the file.
static tensor_t *nn_param(nn_t *nn, const char *what, const uint32_t *dims, float stddev)
{
    tensor_t *t;
    if (nn->file != NULL)
    {
        char name[NN_NAME_SIZE];
        t = tensor_gguf_get(nn->file, nn_name(name, "", nn->nlayers - 1, what));
        bool packed = t != NULL && tensor_dtype(t) != TENSOR_FLOAT32;
        bool ok = t != NULL && (!packed || nn_can_pack(what, tensor_dtype(t), dims));
        for (uint8_t i = 0; ok && i < TENSOR_MAX_DIMS; i++)
        {
            ok = i < tensor_ndims(t) ? tensor_dim(t, i) == dims[i] : dims[i] == 0;
            if (dims[i] == 0)
            {
                break;
            }
        }
        if (!ok)
        {
            fprintf(stderr, "nn: %s is missing, or has the wrong shape or type\n", name);
            return NULL;
        }
        if (packed && !nn->unpack)
        {
            nn->packed = true;
            return t;
        }
        if (packed && (t = tensor_unpack(nn->pool, t)) == NULL)
        {
            return NULL;
        }
    }
    else if (stddev > 0 && nn_has_grad(nn))
    {
        t = tensor_randn(nn->pool, nn->rng, dims, stddev);
    }
    else
    {
        t = tensor_create(nn->pool, dims, NULL);
    }
    if (!nn_has_grad(nn))
    {
        nn->frozen = true;
        return t;
    }
    return tensor_param(nn->pool, t);
}

// What something to train is for. Weight decay leaves NN_BIAS alone, and after nn_lora
// only NN_ADDED is trained.
typedef enum
{
    NN_WEIGHT,
    NN_BIAS, // Or a scale or shift
    NN_ADDED, // By nn_lora
} nn_param_type_t;

// Something to train in a layer
typedef struct
{
    const char *name; // In a saved file, after layer.0.
    tensor_t *t;
    nn_param_type_t type;
} nn_param_t;

// List the weights and biases of a layer, and return how many there are
#define NN_LAYER_PARAMS 32
static size_t nn_layer_params(const nn_layer_t *layer, nn_param_t params[NN_LAYER_PARAMS])
{
    const nn_block_t *block = &layer->block;
    const nn_param_t all[NN_LAYER_PARAMS] = {
        {"weight", layer->weights.w, NN_WEIGHT},
        {"bias", layer->weights.b, NN_BIAS},
        {"memory", layer->weights.u, NN_WEIGHT},
        {"keep.weight", layer->keep.w, NN_WEIGHT},
        {"keep.bias", layer->keep.b, NN_BIAS},
        {"keep.memory", layer->keep.u, NN_WEIGHT},
        {"reset.weight", layer->reset.w, NN_WEIGHT},
        {"reset.bias", layer->reset.b, NN_BIAS},
        {"reset.memory", layer->reset.u, NN_WEIGHT},
        {"positions", layer->positions, NN_WEIGHT},
        {"norm1.scale", block->norm1.scale, NN_BIAS},
        {"norm1.shift", block->norm1.shift, NN_BIAS},
        {"query", block->query.w, NN_WEIGHT},
        {"query.bias", block->query.b, NN_BIAS},
        {"key", block->key.w, NN_WEIGHT},
        {"key.bias", block->key.b, NN_BIAS},
        {"value", block->value.w, NN_WEIGHT},
        {"value.bias", block->value.b, NN_BIAS},
        {"mix", block->mix.w, NN_WEIGHT},
        {"mix.bias", block->mix.b, NN_BIAS},
        {"norm2.scale", block->norm2.scale, NN_BIAS},
        {"norm2.shift", block->norm2.shift, NN_BIAS},
        {"think1.weight", block->think1.w, NN_WEIGHT},
        {"think1.bias", block->think1.b, NN_BIAS},
        {"think2.weight", block->think2.w, NN_WEIGHT},
        {"think2.bias", block->think2.b, NN_BIAS},
        {"scale", layer->norm.scale, NN_BIAS},
        {"shift", layer->norm.shift, NN_BIAS},
        {"query.down", block->query.down, NN_ADDED},
        {"query.up", block->query.up, NN_ADDED},
        {"value.down", block->value.down, NN_ADDED},
        {"value.up", block->value.up, NN_ADDED},
    };
    size_t n = 0;
    for (int i = 0; i < NN_LAYER_PARAMS; i++)
    {
        if (all[i].t != NULL)
        {
            params[n++] = all[i];
        }
    }
    return n;
}

// Whether the network can be trained. After nn_lora it can be, even if its own
// weights have no room for gradients.
static bool nn_can_train(const nn_t *nn)
{
    return nn != NULL && !nn->failed && !nn->packed && (!nn->frozen || nn->rank > 0);
}

// List every weight and bias to train, and return how many there are: none if the
// network failed to build, or can't be trained
#define NN_MAX_PARAMS (NN_LAYER_PARAMS * NN_MAX_LAYERS)
static size_t nn_params(nn_t *nn, tensor_t *params[NN_MAX_PARAMS])
{
    size_t n = 0;
    if (!nn_can_train(nn))
    {
        return 0;
    }
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        nn_param_t layer[NN_LAYER_PARAMS];
        size_t count = nn_layer_params(&nn->layers[i], layer);
        for (size_t j = 0; j < count; j++)
        {
            if (nn->rank == 0 || layer[j].type == NN_ADDED)
            {
                params[n++] = layer[j].t;
            }
        }
    }
    return n;
}

// Report a mistake in how the network is put together, unless there's already
// been one
static void nn_fail(nn_t *nn, const char *message)
{
    if (nn != NULL && !nn->failed)
    {
        fprintf(stderr, "nn: %s\n", message);
        nn->failed = true;
    }
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

nn_t *nn_create(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *nn = tensor_pool_alloc(pool, sizeof(nn_t), NULL);
    if (nn != NULL)
    {
        nn->pool = pool;
        nn->rng = rng;
    }
    return nn;
}

void nn_linear(nn_t *nn, uint32_t in, uint32_t out)
{
    if (in == 0 || out == 0)
    {
        nn_fail(nn, "a linear layer needs at least one input and one output");
        return;
    }
    if (nn != NULL && nn->rows != 0)
    {
        nn_fail(nn, "a linear layer can't follow an image layer without nn_flatten");
        return;
    }
    if (nn != NULL && nn->width != 0 && nn->width != in)
    {
        fprintf(stderr, "nn: linear layer takes %u inputs, but the previous layer has %u outputs\n", in, nn->width);
        nn->failed = true;
        return;
    }
    nn_layer_t *layer = nn_add(nn, NN_LINEAR);
    if (layer == NULL)
    {
        return;
    }
    float stddev = 1.0f / sqrtf((float)in);
    layer->weights.w = nn_param(nn, "weight", (uint32_t[]){in, out, 0}, stddev);
    layer->weights.b = nn_param(nn, "bias", (uint32_t[]){out, 0}, 0);
    if (layer->weights.w == NULL || layer->weights.b == NULL)
    {
        nn->failed = true;
        return;
    }
    nn->width = out;
}

void nn_embedding(nn_t *nn, uint32_t count, uint32_t size, uint32_t length)
{
    if (nn != NULL && (nn->nlayers != 0 || count == 0 || size == 0 || length == 0 || (uint64_t)size * length > UINT32_MAX))
    {
        nn_fail(nn, "nn_embedding must be the first layer, and every size at least 1");
        return;
    }
    nn_layer_t *layer = nn_add(nn, NN_EMBEDDING);
    if (layer == NULL)
    {
        return;
    }
    // Only one row is used at a time, so there's no sum to keep small
    layer->weights.w = nn_param(nn, "weight", (uint32_t[]){count, size, 0}, 1.0f);
    layer->length = length;
    if (layer->weights.w == NULL)
    {
        nn->failed = true;
        return;
    }
    nn->width = size * length;
}

// Make the weights for a sum of the input and the memory, with names starting
// with prefix. Returns false if there isn't room, or while loading, if they
// aren't in the file.
static bool nn_recurrent_weights(nn_t *nn, nn_weights_t *weights, const char *prefix, uint32_t in, uint32_t hidden)
{
    char name[NN_NAME_SIZE];
    snprintf(name, sizeof(name), "%sweight", prefix);
    weights->w = nn_param(nn, name, (uint32_t[]){in, hidden, 0}, 1.0f / sqrtf((float)in));
    snprintf(name, sizeof(name), "%sbias", prefix);
    weights->b = nn_param(nn, name, (uint32_t[]){hidden, 0}, 0);
    snprintf(name, sizeof(name), "%smemory", prefix);
    weights->u = nn_param(nn, name, (uint32_t[]){hidden, hidden, 0}, 1.0f / sqrtf((float)hidden));
    return weights->w != NULL && weights->b != NULL && weights->u != NULL;
}

// nn_rnn and nn_gru
static void nn_recurrent(nn_t *nn, nn_layer_type_t type, uint32_t in, uint32_t hidden)
{
    if (in == 0 || hidden == 0)
    {
        nn_fail(nn, "a recurrent layer needs at least one input, and a memory of at least one value");
        return;
    }
    if (nn != NULL && (nn->rows != 0 || (nn->width != 0 && nn->width != in)))
    {
        nn_fail(nn, "a recurrent layer must take as many inputs as the previous layer has outputs, and can't follow an image");
        return;
    }
    nn_layer_t *layer = nn_add(nn, type);
    if (layer == NULL)
    {
        return;
    }
    bool ok = nn_recurrent_weights(nn, &layer->weights, "", in, hidden);
    if (type == NN_GRU)
    {
        ok = ok && nn_recurrent_weights(nn, &layer->keep, "keep.", in, hidden) &&
             nn_recurrent_weights(nn, &layer->reset, "reset.", in, hidden);
    }
    if (!ok)
    {
        nn->failed = true;
        return;
    }
    nn->width = hidden;
}

void nn_rnn(nn_t *nn, uint32_t in, uint32_t hidden)
{
    nn_recurrent(nn, NN_RNN, in, hidden);
}

void nn_gru(nn_t *nn, uint32_t in, uint32_t hidden)
{
    nn_recurrent(nn, NN_GRU, in, hidden);
}

void nn_tokens(nn_t *nn, uint32_t count, uint32_t width, uint32_t length)
{
    if (nn != NULL && (nn->nlayers != 0 || count == 0 || width == 0 || length == 0))
    {
        nn_fail(nn, "nn_tokens must be the first layer, and every size at least 1");
        return;
    }
    nn_layer_t *layer = nn_add(nn, NN_TOKENS);
    if (layer == NULL)
    {
        return;
    }
    // Small, so that what the blocks add to them counts from the start
    layer->weights.w = nn_param(nn, "weight", (uint32_t[]){count, width, 0}, 0.2f);
    layer->positions = nn_param(nn, "positions", (uint32_t[]){length, width, 0}, 0.2f);
    if (layer->weights.w == NULL || layer->positions == NULL)
    {
        nn->failed = true;
        return;
    }
    nn->width = width;
}

// Make the scale and shift to go after a layernorm. The scale starts at one,
// and the shift at zero, so at first they change nothing.
static bool nn_norm_create(nn_t *nn, nn_norm_t *norm, const char *scale, const char *shift, uint32_t width)
{
    norm->scale = nn_param(nn, scale, (uint32_t[]){width, 0}, 0);
    norm->shift = nn_param(nn, shift, (uint32_t[]){width, 0}, 0);
    for (uint32_t i = 0; nn->file == NULL && norm->scale != NULL && i < width; i++)
    {
        tensor_data(norm->scale)[i] = 1;
    }
    return norm->scale != NULL && norm->shift != NULL;
}

void nn_transformer(nn_t *nn, uint32_t width, uint32_t heads)
{
    nn_transformer_with(nn, width, heads, 0);
}

// Make one of the matrices in the attention, with a bias if it has one
static bool nn_attention_weights(nn_t *nn, nn_weights_t *weights, const char *name, uint32_t width, bool bias)
{
    char with[NN_NAME_SIZE];
    snprintf(with, sizeof(with), "%s.bias", name);
    weights->w = nn_param(nn, name, (uint32_t[]){width, width, 0}, 1.0f / sqrtf((float)width));
    weights->b = bias ? nn_param(nn, with, (uint32_t[]){width, 0}, 0) : NULL;
    return weights->w != NULL && (!bias || weights->b != NULL);
}

void nn_transformer_with(nn_t *nn, uint32_t width, uint32_t heads, uint32_t options)
{
    if (options & ~(NN_ATTENTION_BIAS | NN_THINK_GELU))
    {
        nn_fail(nn, "a transformer has an option which doesn't exist");
        return;
    }
    if (width == 0 || heads == 0 || width % heads != 0 || width > UINT32_MAX / 4)
    {
        nn_fail(nn, "a transformer needs at least one head, and a width which divides by the number of heads");
        return;
    }
    if (nn != NULL && (nn->rows != 0 || (nn->width != 0 && nn->width != width)))
    {
        nn_fail(nn, "a transformer must have the same width as the previous layer, and can't follow an image");
        return;
    }
    nn_layer_t *layer = nn_add(nn, NN_TRANSFORMER);
    if (layer == NULL)
    {
        return;
    }
    nn_block_t *block = &layer->block;
    float stddev = 1.0f / sqrtf((float)width);
    const bool bias = options & NN_ATTENTION_BIAS;
    block->heads = heads;
    block->options = options;
    bool ok = nn_norm_create(nn, &block->norm1, "norm1.scale", "norm1.shift", width);
    ok = nn_attention_weights(nn, &block->query, "query", width, bias) && ok;
    ok = nn_attention_weights(nn, &block->key, "key", width, bias) && ok;
    ok = nn_attention_weights(nn, &block->value, "value", width, bias) && ok;
    ok = nn_attention_weights(nn, &block->mix, "mix", width, bias) && ok;
    ok = nn_norm_create(nn, &block->norm2, "norm2.scale", "norm2.shift", width) && ok;
    block->think1.w = nn_param(nn, "think1.weight", (uint32_t[]){width, 4 * width, 0}, stddev);
    block->think1.b = nn_param(nn, "think1.bias", (uint32_t[]){4 * width, 0}, 0);
    block->think2.w = nn_param(nn, "think2.weight", (uint32_t[]){4 * width, width, 0}, stddev / 2);
    block->think2.b = nn_param(nn, "think2.bias", (uint32_t[]){width, 0}, 0);
    if (!ok || block->think1.w == NULL || block->think1.b == NULL || block->think2.w == NULL || block->think2.b == NULL)
    {
        nn->failed = true;
        return;
    }
    nn->width = width;
}

void nn_layernorm(nn_t *nn, uint32_t width)
{
    if (nn != NULL && (width == 0 || nn->rows != 0 || (nn->width != 0 && nn->width != width)))
    {
        nn_fail(nn, "a layernorm must have the same width as the previous layer, and can't follow an image");
        return;
    }
    nn_layer_t *layer = nn_add(nn, NN_LAYERNORM);
    if (layer == NULL)
    {
        return;
    }
    if (!nn_norm_create(nn, &layer->norm, "scale", "shift", width))
    {
        nn->failed = true;
        return;
    }
    nn->width = width;
}

void nn_scores(nn_t *nn)
{
    if (nn != NULL && !nn->failed && (nn->nlayers == 0 || nn->layers[0].type != NN_TOKENS || nn->width != tensor_dim(nn->layers[0].weights.w, 1)))
    {
        nn_fail(nn, "nn_scores needs a network which starts with nn_tokens, and a previous layer of the same width");
        return;
    }
    if (nn_add(nn, NN_SCORES) != NULL)
    {
        nn->width = tensor_dim(nn->layers[0].weights.w, 0);
    }
}

void nn_image(nn_t *nn, uint32_t rows, uint32_t cols, uint32_t channels)
{
    if (nn != NULL && (nn->nlayers != 0 || rows == 0 || cols == 0 || channels == 0))
    {
        nn_fail(nn, "nn_image must be the first layer, and every size at least 1");
        return;
    }
    nn_layer_t *layer = nn_add(nn, NN_IMAGE);
    if (layer != NULL)
    {
        layer->dims[0] = nn->rows = rows;
        layer->dims[1] = nn->cols = cols;
        layer->dims[2] = nn->width = channels;
    }
}

void nn_conv2d(nn_t *nn, uint32_t in, uint32_t out, uint32_t size)
{
    if (nn != NULL && (nn->rows == 0 || nn->width != in || out == 0 || size % 2 == 0))
    {
        nn_fail(nn, "a convolution needs an image with the right number of channels, at least one filter, and an odd size");
        return;
    }
    nn_layer_t *layer = nn_add(nn, NN_CONV2D);
    if (layer == NULL)
    {
        return;
    }
    // Each output is a sum over one patch, so that's the number of inputs
    float stddev = 1.0f / sqrtf((float)size * size * in);
    layer->weights.w = nn_param(nn, "weight", (uint32_t[]){size, size, in, out, 0}, stddev);
    layer->weights.b = nn_param(nn, "bias", (uint32_t[]){out, 0}, 0);
    if (layer->weights.w == NULL || layer->weights.b == NULL)
    {
        nn->failed = true;
        return;
    }
    nn->width = out;
}

void nn_maxpool2d(nn_t *nn, uint32_t size)
{
    if (nn != NULL && (size == 0 || size > nn->rows || size > nn->cols))
    {
        nn_fail(nn, "max pooling needs an image at least as big as its size");
        return;
    }
    nn_layer_t *layer = nn_add(nn, NN_MAXPOOL2D);
    if (layer != NULL)
    {
        layer->size = size;
        nn->rows /= size;
        nn->cols /= size;
    }
}

void nn_flatten(nn_t *nn)
{
    if (nn != NULL && nn->rows == 0)
    {
        nn_fail(nn, "there's no image to flatten");
        return;
    }
    if (nn_add(nn, NN_FLATTEN) != NULL)
    {
        nn->width *= nn->rows * nn->cols;
        nn->rows = nn->cols = 0;
    }
}

void nn_tanh(nn_t *nn)
{
    nn_add(nn, NN_TANH);
}

void nn_sigmoid(nn_t *nn)
{
    nn_add(nn, NN_SIGMOID);
}

void nn_relu(nn_t *nn)
{
    nn_add(nn, NN_RELU);
}

void nn_gelu(nn_t *nn)
{
    nn_add(nn, NN_GELU);
}

void nn_dropout(nn_t *nn, float p)
{
    if (nn != NULL && !(p >= 0 && p < 1))
    {
        fprintf(stderr, "nn: dropout must be at least 0 and less than 1\n");
        nn->failed = true;
        return;
    }
    nn_layer_t *layer = nn_add(nn, NN_DROPOUT);
    if (layer != NULL)
    {
        layer->p = p;
    }
}

// x . w + h . u + b
static tensor_t *nn_recurrent_sum(tensor_pool_t *pool, const nn_weights_t *weights, tensor_t *x, tensor_t *h)
{
    tensor_t *sum = tensor_add(pool, tensor_matmul(pool, x, weights->w), tensor_matmul(pool, h, weights->u));
    return tensor_add(pool, sum, weights->b);
}

// Return the new memory of a recurrent layer, from the input and the old one
static tensor_t *nn_recurrent_step(tensor_pool_t *pool, const nn_layer_t *layer, tensor_t *x, tensor_t *h)
{
    uint32_t hidden = tensor_dim(layer->weights.w, 1);
    if (tensor_ndims(x) != 2)
    {
        fprintf(stderr, "nn: the input to a recurrent layer must be [batch, in]\n");
        return NULL;
    }
    if (h == NULL)
    {
        h = tensor_mat(pool, tensor_dim(x, 0), hidden, NULL);
    }
    else if (tensor_ndims(h) != 2 || tensor_dim(h, 0) != tensor_dim(x, 0) || tensor_dim(h, 1) != hidden)
    {
        fprintf(stderr, "nn: the memory must be [%u, %u], to match the input and the layer\n", tensor_dim(x, 0), hidden);
        return NULL;
    }
    if (layer->type == NN_RNN)
    {
        return tensor_tanh(pool, nn_recurrent_sum(pool, &layer->weights, x, h));
    }

    // NN_GRU. The last line is keep * h + (1 - keep) * new, rearranged
    tensor_t *keep = tensor_sigmoid(pool, nn_recurrent_sum(pool, &layer->keep, x, h));
    tensor_t *reset = tensor_sigmoid(pool, nn_recurrent_sum(pool, &layer->reset, x, h));
    tensor_t *new = tensor_tanh(pool, nn_recurrent_sum(pool, &layer->weights, x, tensor_mul(pool, reset, h)));
    return tensor_add(pool, new, tensor_mul(pool, keep, tensor_sub(pool, h, new)));
}

static tensor_t *nn_norm(tensor_pool_t *pool, const nn_norm_t *norm, tensor_t *x)
{
    return tensor_add(pool, tensor_mul(pool, tensor_layernorm(pool, x), norm->scale), norm->shift);
}

// x . w + x . down . up + b, where all but the first are optional
static tensor_t *nn_sum(tensor_pool_t *pool, const nn_weights_t *weights, tensor_t *x)
{
    tensor_t *sum = tensor_matmul(pool, x, weights->w);
    if (weights->down != NULL)
    {
        sum = tensor_add(pool, sum, tensor_matmul(pool, tensor_matmul(pool, x, weights->down), weights->up));
    }
    return weights->b ? tensor_add(pool, sum, weights->b) : sum;
}

// Multiply by some weights, and split the result between the heads:
// [batch, n, width] -> [batch, heads, n, width / heads]
static tensor_t *nn_heads(tensor_pool_t *pool, tensor_t *x, const nn_weights_t *weights, uint32_t heads)
{
    uint32_t dims[] = {tensor_dim(x, 0), tensor_dim(x, 1), heads, tensor_dim(x, 2) / heads, 0};
    return tensor_transpose(pool, tensor_reshape(pool, nn_sum(pool, weights, x), dims), 1, 2);
}

// Add the keys or values for some new positions, [1, heads, n, size], to those
// remembered for the positions before, and return all of them together
static tensor_t *nn_remember(tensor_pool_t *pool, float *remembered, uint32_t length, uint32_t before, tensor_t *t)
{
    if (t == NULL)
    {
        return NULL;
    }
    uint32_t heads = tensor_dim(t, 1), n = tensor_dim(t, 2), size = tensor_dim(t, 3);
    tensor_t *all = tensor_create(pool, (uint32_t[]){1, heads, before + n, size, 0}, NULL);
    for (uint32_t h = 0; all != NULL && h < heads; h++)
    {
        float *head = remembered + (size_t)h * length * size;
        memcpy(head + (size_t)before * size, tensor_data(t) + (size_t)h * n * size, (size_t)n * size * sizeof(float));
        memcpy(tensor_data(all) + (size_t)h * (before + n) * size, head, (size_t)(before + n) * size * sizeof(float));
    }
    return all;
}

// Let each position look at itself and the ones before it. Returns a mixture
// of what it found: [batch, n, width]. With something remembered, x only has the
// new positions, and they look at the remembered ones too.
static tensor_t *nn_attention(tensor_pool_t *pool, const nn_block_t *block, tensor_t *x, const nn_remembered_t *remembered, uint32_t length, uint32_t before)
{
    uint32_t batch = tensor_dim(x, 0), n = tensor_dim(x, 1), width = tensor_dim(x, 2);
    tensor_t *q = nn_heads(pool, x, &block->query, block->heads);
    tensor_t *k = nn_heads(pool, x, &block->key, block->heads);
    tensor_t *v = nn_heads(pool, x, &block->value, block->heads);
    if (remembered != NULL)
    {
        k = nn_remember(pool, remembered->keys, length, before, k);
        v = nn_remember(pool, remembered->values, length, before, v);
    }

    // How well each query matches each key: [batch, heads, n, before + n]
    tensor_t *scores = tensor_matmul(pool, q, tensor_transpose(pool, k, 2, 3));
    scores = tensor_mul(pool, scores, tensor_scalar(pool, 1 / sqrtf((float)(width / block->heads))));

    // Hide what comes later
    uint32_t all = before + n;
    tensor_t *mask = tensor_mat(pool, n, all, NULL);
    for (uint32_t i = 0; mask != NULL && i < n; i++)
    {
        for (uint32_t j = before + i + 1; j < all; j++)
        {
            tensor_data(mask)[(size_t)i * all + j] = -INFINITY;
        }
    }

    // Turn the scores into shares, mix the values, and join the heads
    tensor_t *shares = tensor_softmax(pool, tensor_add(pool, scores, mask));
    tensor_t *mixed = tensor_transpose(pool, tensor_matmul(pool, shares, v), 1, 2);
    return nn_sum(pool, &block->mix, tensor_reshape(pool, mixed, (uint32_t[]){batch, n, width, 0}));
}

// Each position by itself, through two linear layers
static tensor_t *nn_think(tensor_pool_t *pool, const nn_block_t *block, tensor_t *x)
{
    tensor_t *h = nn_sum(pool, &block->think1, x);
    h = block->options & NN_THINK_GELU ? tensor_gelu(pool, h) : tensor_relu(pool, h);
    return nn_sum(pool, &block->think2, h);
}

static tensor_t *nn_transformer_run(tensor_pool_t *pool, const nn_block_t *block, tensor_t *x, const nn_remembered_t *remembered, uint32_t length, uint32_t before)
{
    if (tensor_ndims(x) != 3 || tensor_dim(x, 2) != tensor_dim(block->query.w, 0))
    {
        fprintf(stderr, "nn: the input to a transformer must be [batch, n, %u]\n", tensor_dim(block->query.w, 0));
        return NULL;
    }
    // What's found is added to x, rather than replacing it
    tensor_t *normal = nn_norm(pool, &block->norm1, x);
    x = normal ? tensor_add(pool, x, nn_attention(pool, block, normal, remembered, length, before)) : NULL;
    return tensor_add(pool, x, nn_think(pool, block, nn_norm(pool, &block->norm2, x)));
}

// Add each token's row to the row for its position. There can be some positions
// before the first.
static tensor_t *nn_tokens_run(tensor_pool_t *pool, const nn_layer_t *layer, tensor_t *x, uint32_t before)
{
    uint32_t length = tensor_dim(layer->positions, 0);
    if (tensor_ndims(x) != 2 || tensor_dtype(x) != TENSOR_INT32 || tensor_dim(x, 1) > length - before)
    {
        fprintf(stderr, "nn: tokens must be int32 [batch, n], with n at most %u\n", length);
        return NULL;
    }
    return tensor_add(pool, tensor_gather(pool, layer->weights.w, x), tensor_slice(pool, layer->positions, before, tensor_dim(x, 1)));
}

// Run every layer. The state is for recurrent layers, and the memory is for
// transformers. Either can be NULL.
static tensor_t *nn_layers_run(tensor_pool_t *pool, nn_t *nn, tensor_t *x, nn_state_t *state, nn_memory_t *memory, bool training)
{
    if (nn == NULL || nn->failed)
    {
        return NULL;
    }
    // The state only changes if every layer works
    nn_state_t next = state ? *state : (nn_state_t){0};
    uint32_t before = memory ? memory->n : 0, length = memory ? tensor_dim(nn->layers[0].positions, 0) : 0;
    for (uint32_t i = 0; i < nn->nlayers && x != NULL; i++)
    {
        nn_layer_t *layer = &nn->layers[i];
        if (memory != NULL && i == nn->nlayers - 1 && (layer->type == NN_LINEAR || layer->type == NN_SCORES) && tensor_ndims(x) == 3)
        {
            // With a memory, it's writing, so only the last position is needed.
            // Scores for every token take a lot of time and memory.
            uint32_t n = tensor_dim(x, 1), width = tensor_dim(x, 2);
            x = tensor_slice(pool, tensor_reshape(pool, x, (uint32_t[]){n, width, 0}), n - 1, 1);
            x = tensor_reshape(pool, x, (uint32_t[]){1, 1, width, 0});
        }
        switch (layer->type)
        {
        case NN_LINEAR:
            x = tensor_add(pool, tensor_matmul(pool, x, layer->weights.w), layer->weights.b);
            break;
        case NN_TANH:
            x = tensor_tanh(pool, x);
            break;
        case NN_SIGMOID:
            x = tensor_sigmoid(pool, x);
            break;
        case NN_RELU:
            x = tensor_relu(pool, x);
            break;
        case NN_GELU:
            x = tensor_gelu(pool, x);
            break;
        case NN_DROPOUT:
            if (training && nn->rng == NULL)
            {
                fprintf(stderr, "nn: dropout needs a random number generator\n");
                return NULL;
            }
            x = training ? tensor_dropout(pool, nn->rng, x, layer->p) : x;
            break;
        case NN_IMAGE:
            if (tensor_ndims(x) == 0)
            {
                fprintf(stderr, "nn: the input needs a batch dimension\n");
                return NULL;
            }
            x = tensor_reshape(pool, x, (uint32_t[]){tensor_dim(x, 0), layer->dims[0], layer->dims[1], layer->dims[2], 0});
            break;
        case NN_EMBEDDING:
            if (tensor_ndims(x) != 2 || tensor_dim(x, 1) != layer->length)
            {
                fprintf(stderr, "nn: the input to an embedding must be [batch, %u]\n", layer->length);
                return NULL;
            }
            x = tensor_reshape(pool, tensor_gather(pool, layer->weights.w, x), (uint32_t[]){tensor_dim(x, 0), layer->length * tensor_dim(layer->weights.w, 1), 0});
            break;
        case NN_CONV2D:
            x = tensor_add(pool, tensor_conv2d(pool, x, layer->weights.w), layer->weights.b);
            break;
        case NN_MAXPOOL2D:
            x = tensor_maxpool2d(pool, x, layer->size);
            break;
        case NN_FLATTEN:
            x = tensor_reshape(pool, x, (uint32_t[]){tensor_dim(x, 0), tensor_nelems(x) / tensor_dim(x, 0), 0});
            break;
        case NN_RNN:
        case NN_GRU:
            if (state == NULL)
            {
                fprintf(stderr, "nn: a network with a recurrent layer needs nn_forward_step\n");
                return NULL;
            }
            x = next.h[i] = nn_recurrent_step(pool, layer, x, next.h[i]);
            break;
        case NN_TOKENS:
        case NN_TRANSFORMER:
            if (state != NULL)
            {
                fprintf(stderr, "nn: a network with tokens or a transformer reads every position at once, so it needs nn_forward\n");
                return NULL;
            }
            if (layer->type == NN_TOKENS)
            {
                x = nn_tokens_run(pool, layer, x, before);
            }
            else
            {
                x = nn_transformer_run(pool, &layer->block, x, memory ? &memory->layers[i] : NULL, length, before);
            }
            break;
        case NN_LAYERNORM:
            x = nn_norm(pool, &layer->norm, x);
            break;
        case NN_SCORES:
            x = tensor_matmul_t(pool, x, nn->layers[0].weights.w);
            break;
        case NN_LAYER_TYPES:
            break;
        }
    }
    if (state != NULL && x != NULL)
    {
        *state = next;
    }
    return x;
}

// The same, only making room for gradients when training
static tensor_t *nn_run(tensor_pool_t *pool, nn_t *nn, tensor_t *x, nn_state_t *state, nn_memory_t *memory, bool training)
{
    if (training && nn != NULL && !nn->failed && !nn_can_train(nn))
    {
        fprintf(stderr, "nn: a network %s can't be trained\n", nn->packed ? "with packed weights" : "without room for gradients");
        return NULL;
    }
    bool grad = tensor_pool_use_grad(pool, false);
    tensor_pool_use_grad(pool, grad && training);
    x = nn_layers_run(pool, nn, x, state, memory, training);
    tensor_pool_use_grad(pool, grad);
    return x;
}

tensor_t *nn_forward(tensor_pool_t *pool, nn_t *nn, tensor_t *x)
{
    return nn_run(pool, nn, x, NULL, NULL, false);
}

tensor_t *nn_forward_train(tensor_pool_t *pool, nn_t *nn, tensor_t *x)
{
    return nn_run(pool, nn, x, NULL, NULL, true);
}

tensor_t *nn_forward_step(tensor_pool_t *pool, nn_t *nn, tensor_t *x, nn_state_t *state)
{
    return nn_run(pool, nn, x, state, NULL, false);
}

tensor_t *nn_forward_step_train(tensor_pool_t *pool, nn_t *nn, tensor_t *x, nn_state_t *state)
{
    return nn_run(pool, nn, x, state, NULL, true);
}

// Read the tokens, and pick the next one. With a memory, it only reads those
// which are new. Returns -1 on error.
static int32_t nn_next_token(tensor_pool_t *pool, nn_t *nn, nn_memory_t *memory, const int32_t *tokens, uint32_t n, float temperature)
{
    if (memory != NULL)
    {
        // Keep what it remembers for as long as the tokens are the same. The last
        // one is always read, as that's where the prediction comes from.
        uint32_t same = 0;
        while (same < memory->n && same < n - 1 && memory->tokens[same] == tokens[same])
        {
            same++;
        }
        memory->n = same;
    }
    uint32_t before = memory ? memory->n : 0, count = tensor_dim(nn->layers[0].weights.w, 0);
    tensor_t *logits = nn_run(pool, nn, tensor_create_int32(pool, (uint32_t[]){1, n - before, 0}, tokens + before), NULL, memory, false);
    if (logits == NULL)
    {
        return -1;
    }
    if (memory != NULL)
    {
        memcpy(memory->tokens + before, tokens + before, (n - before) * sizeof(int32_t));
        memory->n = n;
    }
    if (tensor_ndims(logits) != 3 || tensor_dim(logits, 2) != count)
    {
        fprintf(stderr, "nn: generating needs a network with one output for each of its %u tokens\n", count);
        return -1;
    }
    // Only the prediction at the last position is new
    uint32_t nrows = tensor_dim(logits, 1);
    tensor_t *rows = tensor_reshape(pool, logits, (uint32_t[]){nrows, count, 0});
    tensor_t *next = tensor_sample(pool, nn->rng, tensor_slice(pool, rows, nrows - 1, 1), temperature);
    return next ? tensor_data_int32(next)[0] : -1;
}

nn_memory_t *nn_memory_create(tensor_pool_t *pool, nn_t *nn)
{
    if (nn == NULL || nn->failed || nn->nlayers == 0 || nn->layers[0].type != NN_TOKENS)
    {
        fprintf(stderr, "nn: a memory needs a network which starts with nn_tokens\n");
        return NULL;
    }
    uint32_t length = tensor_dim(nn->layers[0].positions, 0);
    nn_memory_t *memory = tensor_pool_alloc(pool, sizeof(nn_memory_t), NULL);
    if (memory == NULL || (memory->tokens = tensor_pool_alloc(pool, length * sizeof(int32_t), NULL)) == NULL)
    {
        return NULL;
    }
    memory->nn = nn;
    memory->nlayers = nn->nlayers;
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        if (nn->layers[i].type == NN_TRANSFORMER)
        {
            size_t size = (size_t)length * tensor_dim(nn->layers[i].block.query.w, 0) * sizeof(float);
            nn_remembered_t *layer = &memory->layers[i];
            layer->keys = tensor_pool_alloc(pool, size, NULL);
            layer->values = tensor_pool_alloc(pool, size, NULL);
            if (layer->keys == NULL || layer->values == NULL)
            {
                return NULL;
            }
        }
    }
    return memory;
}

uint32_t nn_generate(tensor_pool_t *pool, nn_t *nn, nn_memory_t *memory, int32_t *tokens, uint32_t n, uint32_t max, int32_t end, float temperature)
{
    if (nn == NULL || nn->failed)
    {
        return 0;
    }
    if (nn->nlayers == 0 || nn->layers[0].type != NN_TOKENS || nn->rng == NULL)
    {
        fprintf(stderr, "nn: generating needs a network which starts with nn_tokens, and a random number generator\n");
        return 0;
    }
    if (memory != NULL && memory->nn != nn)
    {
        fprintf(stderr, "nn: the memory belongs to another network\n");
        return 0;
    }
    if (memory != NULL && memory->nlayers != nn->nlayers)
    {
        fprintf(stderr, "nn: the network has more layers than when the memory was created\n");
        return 0;
    }
    uint32_t length = tensor_dim(nn->layers[0].positions, 0);
    if (n == 0 || n > max || max - 1 > length)
    {
        fprintf(stderr, "nn: generating needs at least one token to start from, and at most %u in the end\n", length + 1);
        return 0;
    }
    // What's remembered is copied while the network runs, so it can't run later
    uint32_t lazy = tensor_pool_lazy(pool, 0);
    while (n < max)
    {
        // Only the token is needed afterwards, so free everything else
        size_t used = tensor_pool_used(pool);
        int32_t token = nn_next_token(pool, nn, memory, tokens, n, temperature);
        tensor_pool_rewind(pool, used);
        if (token < 0)
        {
            n = 0;
            break;
        }
        if (token == end)
        {
            break;
        }
        tokens[n++] = token;
    }
    tensor_pool_lazy(pool, lazy);
    return n;
}

void nn_sgd(nn_t *nn, float lr)
{
    tensor_t *params[NN_MAX_PARAMS];
    tensor_sgd(params, nn_params(nn, params), lr);
}

bool nn_momentum(nn_t *nn, float lr, float beta)
{
    tensor_t *params[NN_MAX_PARAMS];
    size_t nparams = nn_params(nn, params);
    return nparams > 0 && tensor_momentum(params, nparams, lr, beta);
}

bool nn_adam(nn_t *nn, float lr)
{
    tensor_t *params[NN_MAX_PARAMS];
    size_t nparams = nn_params(nn, params);
    return nparams > 0 && tensor_adam(params, nparams, lr);
}

void nn_weight_decay(nn_t *nn, float lr, float decay)
{
    if (!nn_can_train(nn))
    {
        return;
    }
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        nn_param_t params[NN_LAYER_PARAMS];
        size_t count = nn_layer_params(&nn->layers[i], params);
        for (size_t j = 0; j < count; j++)
        {
            if (params[j].type == (nn->rank > 0 ? NN_ADDED : NN_WEIGHT))
            {
                tensor_weight_decay(&params[j].t, 1, lr, decay);
            }
        }
    }
}

float nn_clip_grad(nn_t *nn, float max)
{
    tensor_t *params[NN_MAX_PARAMS];
    size_t nparams = nn_params(nn, params);
    return nparams > 0 ? tensor_clip_grad(params, nparams, max) : NAN;
}

void nn_zero_grad(nn_t *nn)
{
    tensor_t *params[NN_MAX_PARAMS];
    size_t nparams = nn_params(nn, params);
    for (size_t i = 0; i < nparams; i++)
    {
        tensor_zero_grad(params[i]);
    }
}

tensor_t *nn_weight(nn_t *nn, uint32_t layer)
{
    return nn != NULL && layer < nn->nlayers ? nn->layers[layer].weights.w : NULL;
}

tensor_t *nn_find(nn_t *nn, uint32_t layer, const char *name)
{
    nn_param_t params[NN_LAYER_PARAMS];
    size_t count = nn != NULL && layer < nn->nlayers ? nn_layer_params(&nn->layers[layer], params) : 0;
    for (size_t i = 0; i < count; i++)
    {
        if (strcmp(params[i].name, name) == 0)
        {
            return params[i].t;
        }
    }
    return NULL;
}

void nn_print(nn_t *nn)
{
    if (nn == NULL)
    {
        printf("nn: NULL\n");
        return;
    }
    uint32_t nparams = 0;
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        nn_layer_t *layer = &nn->layers[i];
        nn_param_t params[NN_LAYER_PARAMS];
        size_t count = nn_layer_params(layer, params);
        for (size_t j = 0; j < count; j++)
        {
            nparams += tensor_nelems(params[j].t);
        }
        switch (layer->type)
        {
        case NN_LINEAR:
            if (layer->weights.w == NULL || layer->weights.b == NULL)
            {
                printf("  linear   (out of memory)\n");
                break;
            }
            printf("  linear   %u -> %u\n", tensor_dim(layer->weights.w, 0), tensor_dim(layer->weights.w, 1));
            break;
        case NN_TANH:
            printf("  tanh\n");
            break;
        case NN_SIGMOID:
            printf("  sigmoid\n");
            break;
        case NN_RELU:
            printf("  relu\n");
            break;
        case NN_GELU:
            printf("  gelu\n");
            break;
        case NN_SCORES:
            printf("  scores   for %u, sharing the table of tokens\n", tensor_dim(nn->layers[0].weights.w, 0));
            break;
        case NN_DROPOUT:
            printf("  dropout  %g\n", layer->p);
            break;
        case NN_IMAGE:
            printf("  image    %ux%ux%u\n", layer->dims[0], layer->dims[1], layer->dims[2]);
            break;
        case NN_CONV2D:
            if (layer->weights.w == NULL || layer->weights.b == NULL)
            {
                printf("  conv2d   (out of memory)\n");
                break;
            }
            printf("  conv2d   %u -> %u, %ux%u\n", tensor_dim(layer->weights.w, 2), tensor_dim(layer->weights.w, 3), tensor_dim(layer->weights.w, 0), tensor_dim(layer->weights.w, 1));
            break;
        case NN_EMBEDDING:
            if (layer->weights.w == NULL)
            {
                printf("  embed    (out of memory)\n");
                break;
            }
            printf("  embed    %u of %u, x %u\n", tensor_dim(layer->weights.w, 0), tensor_dim(layer->weights.w, 1), layer->length);
            break;
        case NN_RNN:
        case NN_GRU:
            if (layer->weights.w == NULL)
            {
                printf("  %-8s (out of memory)\n", nn_layer_names[layer->type]);
                break;
            }
            printf("  %-8s %u -> %u\n", nn_layer_names[layer->type], tensor_dim(layer->weights.w, 0), tensor_dim(layer->weights.w, 1));
            break;
        case NN_TOKENS:
            if (layer->weights.w == NULL || layer->positions == NULL)
            {
                printf("  tokens   (out of memory)\n");
                break;
            }
            printf("  tokens   %u of %u, up to %u at once\n", tensor_dim(layer->weights.w, 0), tensor_dim(layer->weights.w, 1), tensor_dim(layer->positions, 0));
            break;
        case NN_TRANSFORMER:
            if (layer->block.query.w == NULL)
            {
                printf("  transformer (out of memory)\n");
                break;
            }
            printf("  transformer %u, %u head%s%s%s%s\n", tensor_dim(layer->block.query.w, 0), layer->block.heads, layer->block.heads == 1 ? "" : "s",
                   layer->block.options & NN_ATTENTION_BIAS ? ", with biases" : "", layer->block.options & NN_THINK_GELU ? ", gelu" : "", layer->block.query.down ? ", lora" : "");
            break;
        case NN_LAYERNORM:
            if (layer->norm.scale == NULL)
            {
                printf("  layernorm (out of memory)\n");
                break;
            }
            printf("  layernorm %u\n", tensor_dim(layer->norm.scale, 0));
            break;
        case NN_MAXPOOL2D:
            printf("  maxpool  %ux%u\n", layer->size, layer->size);
            break;
        case NN_FLATTEN:
            printf("  flatten\n");
            break;
        case NN_LAYER_TYPES:
            break;
        }
    }
    printf("  %u parameters%s\n", nparams, nn->failed ? " (failed to build)" : "");
}

///////////////////////////////////////////////////////////////////////////////
// SAVE AND LOAD
//
// Only what can't be worked out from the weights is stored with each layer. A
// linear layer's sizes, for example, are the shape of its weight.

// Keys start with general.architecture, as they do in other GGUF files
#define NN_ARCHITECTURE "ctensor"
#define NN_PREFIX NN_ARCHITECTURE "."

// Decide how to pack a weight when it's saved: the type, or TENSOR_FLOAT32 to leave
// it as it is
static tensor_dtype_t nn_pack_type(const nn_t *nn, const nn_layer_t *layer, const nn_param_t *param, tensor_dtype_t dtype)
{
    // nn_scores needs more precision than 4 bits. A few of the numbers it multiplies
    // the table by can be far larger than the others. Then a small error in the table
    // makes a larger difference to a score than which token it's for.
    for (uint32_t i = 0; dtype == TENSOR_Q4 && layer->type == NN_TOKENS && i < nn->nlayers; i++)
    {
        dtype = nn->layers[i].type == NN_SCORES ? TENSOR_Q8 : dtype;
    }
    uint32_t dims[TENSOR_MAX_DIMS + 1] = {0};
    for (uint8_t i = 0; i < tensor_ndims(param->t); i++)
    {
        dims[i] = tensor_dim(param->t, i);
    }
    return dtype != TENSOR_FLOAT32 && param->type == NN_WEIGHT && nn_can_pack(param->name, dtype, dims) ? dtype : TENSOR_FLOAT32;
}

// The weight to save: t itself, or a packed copy of it. Sets blocks if it has any.
static tensor_t *nn_pack(tensor_pool_t *pool, tensor_t *t, tensor_dtype_t dtype, bool *blocks)
{
    t = dtype != TENSOR_FLOAT32 ? tensor_pack(pool, t, dtype) : t;
    *blocks = *blocks || (t != NULL && (tensor_dtype(t) == TENSOR_Q8 || tensor_dtype(t) == TENSOR_Q4));
    return t;
}

// Save a network, packing its weights into a type unless that's float32
static bool nn_write(nn_t *nn, const char *path, tensor_dtype_t dtype)
{
    if (nn == NULL || nn->failed)
    {
        fprintf(stderr, "nn: can't save a network which failed to build\n");
        return false;
    }
    if (nn->rank > 0)
    {
        fprintf(stderr, "nn: after nn_lora, save what it added with nn_lora_save, or use nn_lora_merge first\n");
        return false;
    }

    // This needs room for the names, and for a copy of any weights to pack
    size_t size = 256 * 1024;
    for (uint32_t i = 0; dtype != TENSOR_FLOAT32 && i < nn->nlayers; i++)
    {
        nn_param_t params[NN_LAYER_PARAMS];
        for (size_t j = nn_layer_params(&nn->layers[i], params); j > 0; j--)
        {
            // And a little more for each, as it's a tensor too
            tensor_dtype_t to = nn_pack_type(nn, &nn->layers[i], &params[j - 1], dtype);
            size += to != TENSOR_FLOAT32 ? tensor_dtype_bytes(to, tensor_nelems(params[j - 1].t)) + 1024 : 0;
        }
    }
    bool blocks = false;
    tensor_pool_t *pool = tensor_pool_create(size);
    tensor_gguf_t *file = pool ? tensor_gguf_create(pool) : NULL;
    bool ok = tensor_gguf_set_string(file, "general.architecture", NN_ARCHITECTURE) &&
              tensor_gguf_set_uint32(file, NN_PREFIX "layer_count", nn->nlayers);
    for (uint32_t i = 0; ok && i < nn->nlayers; i++)
    {
        nn_layer_t *layer = &nn->layers[i];
        char name[NN_NAME_SIZE];
        ok = tensor_gguf_set_string(file, nn_name(name, NN_PREFIX, i, "type"), nn_layer_names[layer->type]);
        nn_param_t params[NN_LAYER_PARAMS];
        size_t count = nn_layer_params(layer, params);
        for (size_t j = 0; j < count; j++)
        {
            ok = ok && tensor_gguf_add(file, nn_name(name, "", i, params[j].name), nn_pack(pool, params[j].t, nn_pack_type(nn, layer, &params[j], dtype), &blocks));
        }
        if (layer->type == NN_EMBEDDING)
        {
            ok = ok && tensor_gguf_set_uint32(file, nn_name(name, NN_PREFIX, i, "length"), layer->length);
        }
        if (layer->type == NN_TRANSFORMER)
        {
            ok = ok && tensor_gguf_set_uint32(file, nn_name(name, NN_PREFIX, i, "heads"), layer->block.heads);
            ok = ok && (layer->block.options == 0 || tensor_gguf_set_uint32(file, nn_name(name, NN_PREFIX, i, "options"), layer->block.options));
        }
        if (layer->type == NN_DROPOUT)
        {
            ok = ok && tensor_gguf_set_float32(file, nn_name(name, NN_PREFIX, i, "p"), layer->p);
        }
        if (layer->type == NN_MAXPOOL2D)
        {
            ok = ok && tensor_gguf_set_uint32(file, nn_name(name, NN_PREFIX, i, "size"), layer->size);
        }
        if (layer->type == NN_IMAGE)
        {
            ok = ok && tensor_gguf_set_uint32(file, nn_name(name, NN_PREFIX, i, "rows"), layer->dims[0]) &&
                 tensor_gguf_set_uint32(file, nn_name(name, NN_PREFIX, i, "cols"), layer->dims[1]) &&
                 tensor_gguf_set_uint32(file, nn_name(name, NN_PREFIX, i, "channels"), layer->dims[2]);
        }
    }
    // Other programs which read GGUF files look for this, if there are blocks
    ok = ok && (!blocks || tensor_gguf_set_uint32(file, "general.quantization_version", 2));
    if (!ok)
    {
        fprintf(stderr, "nn: out of memory\n");
    }
    ok = ok && tensor_gguf_write(file, path);
    tensor_pool_destroy(pool);
    return ok;
}

bool nn_save(nn_t *nn, const char *path)
{
    // The weights are saved as they are, packed or not
    return nn_write(nn, path, TENSOR_FLOAT32);
}

bool nn_save_as(nn_t *nn, const char *path, tensor_dtype_t dtype)
{
    if (dtype == TENSOR_INT32 || (nn != NULL && nn->packed))
    {
        fprintf(stderr, "nn: %s\n", dtype == TENSOR_INT32 ? "weights can't be saved as int32" : "the weights are packed already: start from the original network");
        return false;
    }
    return nn_write(nn, path, dtype);
}

// Read a number belonging to the next layer
static uint32_t nn_get_uint32(nn_t *nn, const char *what)
{
    char name[NN_NAME_SIZE];
    uint32_t value = 0;
    if (!tensor_gguf_get_uint32(nn->file, nn_name(name, NN_PREFIX, nn->nlayers, what), &value))
    {
        fprintf(stderr, "nn: %s is missing\n", name);
        nn->failed = true;
    }
    return value;
}

// Add the next layer from the file, using the same functions as when building
// a network, so the same checks apply
static void nn_load_layer(nn_t *nn)
{
    char name[NN_NAME_SIZE];
    const char *type = tensor_gguf_get_string(nn->file, nn_name(name, NN_PREFIX, nn->nlayers, "type"));
    int found = 0;
    while (type != NULL && found < NN_LAYER_TYPES && strcmp(type, nn_layer_names[found]) != 0)
    {
        found++;
    }
    if (type == NULL || found == NN_LAYER_TYPES)
    {
        fprintf(stderr, "nn: %s is missing, or not a type of layer\n", name);
        nn->failed = true;
        return;
    }

    // The weight which gives the layer its sizes, and how many dimensions it has
    const char *what = found == NN_TRANSFORMER ? "query" : found == NN_LAYERNORM ? "scale" : "weight";
    const uint8_t ndims[NN_LAYER_TYPES] = {
        [NN_LINEAR] = 2, [NN_EMBEDDING] = 2, [NN_RNN] = 2, [NN_GRU] = 2, [NN_TOKENS] = 2, [NN_TRANSFORMER] = 2, [NN_CONV2D] = 4, [NN_LAYERNORM] = 1,
    };
    tensor_t *w = tensor_gguf_get(nn->file, nn_name(name, "", nn->nlayers, what));
    bool ok = ndims[found] == 0 || (w != NULL && tensor_ndims(w) == ndims[found]);
    tensor_t *positions = NULL;
    if (ok && found == NN_TOKENS)
    {
        positions = tensor_gguf_get(nn->file, nn_name(name, "", nn->nlayers, "positions"));
        ok = positions != NULL && tensor_ndims(positions) == 2;
    }
    if (!ok)
    {
        fprintf(stderr, "nn: %s is missing, or has the wrong shape\n", name);
        nn->failed = true;
        return;
    }

    switch ((nn_layer_type_t)found)
    {
    case NN_LINEAR:
        nn_linear(nn, tensor_dim(w, 0), tensor_dim(w, 1));
        break;
    case NN_CONV2D:
        nn_conv2d(nn, tensor_dim(w, 2), tensor_dim(w, 3), tensor_dim(w, 0));
        break;
    case NN_TANH:
        nn_tanh(nn);
        break;
    case NN_SIGMOID:
        nn_sigmoid(nn);
        break;
    case NN_RELU:
        nn_relu(nn);
        break;
    case NN_GELU:
        nn_gelu(nn);
        break;
    case NN_SCORES:
        nn_scores(nn);
        break;
    case NN_DROPOUT:
    {
        float p;
        if (!tensor_gguf_get_float32(nn->file, nn_name(name, NN_PREFIX, nn->nlayers, "p"), &p))
        {
            fprintf(stderr, "nn: %s is missing\n", name);
            nn->failed = true;
            return;
        }
        nn_dropout(nn, p);
        break;
    }
    case NN_IMAGE:
    {
        uint32_t rows = nn_get_uint32(nn, "rows"), cols = nn_get_uint32(nn, "cols");
        nn_image(nn, rows, cols, nn_get_uint32(nn, "channels"));
        break;
    }
    case NN_MAXPOOL2D:
        nn_maxpool2d(nn, nn_get_uint32(nn, "size"));
        break;
    case NN_FLATTEN:
        nn_flatten(nn);
        break;
    case NN_EMBEDDING:
        nn_embedding(nn, tensor_dim(w, 0), tensor_dim(w, 1), nn_get_uint32(nn, "length"));
        break;
    case NN_RNN:
        nn_rnn(nn, tensor_dim(w, 0), tensor_dim(w, 1));
        break;
    case NN_GRU:
        nn_gru(nn, tensor_dim(w, 0), tensor_dim(w, 1));
        break;
    case NN_TOKENS:
        nn_tokens(nn, tensor_dim(w, 0), tensor_dim(w, 1), tensor_dim(positions, 0));
        break;
    case NN_TRANSFORMER:
    {
        uint32_t options = 0; // It's only there if there are some
        tensor_gguf_get_uint32(nn->file, nn_name(name, NN_PREFIX, nn->nlayers, "options"), &options);
        nn_transformer_with(nn, tensor_dim(w, 0), nn_get_uint32(nn, "heads"), options);
        break;
    }
    case NN_LAYERNORM:
        nn_layernorm(nn, tensor_dim(w, 0));
        break;
    case NN_LAYER_TYPES:
        break;
    }
}

static nn_t *nn_load_file(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, bool unpack)
{
    tensor_gguf_t *file = tensor_gguf_read(pool, path);
    nn_t *nn = file ? nn_create(pool, rng) : NULL;
    if (nn == NULL)
    {
        return NULL;
    }
    const char *architecture = tensor_gguf_get_string(file, "general.architecture");
    uint32_t nlayers;
    if (architecture == NULL || strcmp(architecture, NN_ARCHITECTURE) != 0 ||
        !tensor_gguf_get_uint32(file, NN_PREFIX "layer_count", &nlayers))
    {
        fprintf(stderr, "nn: %s wasn't saved by nn_save\n", path);
        return NULL;
    }
    nn->file = file;
    nn->unpack = unpack;
    for (uint32_t i = 0; i < nlayers && !nn->failed; i++)
    {
        nn_load_layer(nn);
    }
    nn->file = NULL;
    if (nn->failed)
    {
        fprintf(stderr, "nn: can't load %s\n", path);
        return NULL;
    }
    return nn;
}

nn_t *nn_load(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path)
{
    return nn_load_file(pool, rng, path, false);
}

nn_t *nn_load_unpacked(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path)
{
    return nn_load_file(pool, rng, path, true);
}

///////////////////////////////////////////////////////////////////////////////
// LORA

#define NN_LORA_ARCHITECTURE NN_ARCHITECTURE ".lora"

// The weights of a block which nn_lora adds to
#define NN_LORA_WEIGHTS 2
static void nn_lora_weights(nn_layer_t *layer, nn_weights_t *weights[NN_LORA_WEIGHTS])
{
    weights[0] = &layer->block.query;
    weights[1] = &layer->block.value;
}

// Whether LoRA can be added to the network. Prints the reason if it can't.
static bool nn_can_lora(const nn_t *nn)
{
    bool ok = nn != NULL && !nn->failed && nn->frozen && !nn->packed && nn->rank == 0;
    if (!ok)
    {
        fprintf(stderr, "nn: LoRA needs a network with float32 weights, and no room for gradients\n");
    }
    return ok;
}

// Add the matrices. To load them they don't need random numbers, and rng is NULL: the
// next ones are then the same as without the matrices.
static bool nn_lora_add(nn_t *nn, uint32_t rank, tensor_math_rand_generator_t *rng)
{
    if (!nn_can_lora(nn))
    {
        return false;
    }
    if (rank == 0)
    {
        fprintf(stderr, "nn: the rank can't be zero\n");
        return false;
    }

    // Only these have room for gradients. Nothing is added to the network until there
    // was room for all of them.
    tensor_t *added[NN_MAX_LAYERS][NN_LORA_WEIGHTS][2] = {0};
    bool ok = true, any = false;
    bool grad = tensor_pool_use_grad(nn->pool, true);
    for (uint32_t i = 0; ok && i < nn->nlayers; i++)
    {
        uint32_t width = nn->layers[i].type == NN_TRANSFORMER ? tensor_dim(nn->layers[i].block.query.w, 0) : 0;
        for (int j = 0; ok && width > 0 && j < NN_LORA_WEIGHTS; j++)
        {
            // One starts at zero, so at first nothing changes. They can't both be, as
            // then neither would have a gradient.
            added[i][j][0] = tensor_param(nn->pool, rng ? tensor_randn(nn->pool, rng, (uint32_t[]){width, rank, 0}, 1 / sqrtf((float)width)) : tensor_mat(nn->pool, width, rank, NULL));
            added[i][j][1] = tensor_param(nn->pool, tensor_mat(nn->pool, rank, width, NULL));
            ok = added[i][j][0] != NULL && added[i][j][1] != NULL;
            any = true;
        }
    }
    tensor_pool_use_grad(nn->pool, grad);
    if (!ok || !any)
    {
        fprintf(stderr, "nn: %s\n", any ? "out of memory" : "nn_lora needs a network with nn_transformer");
        return false;
    }
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        nn_weights_t *weights[NN_LORA_WEIGHTS];
        nn_lora_weights(&nn->layers[i], weights);
        for (int j = 0; j < NN_LORA_WEIGHTS; j++)
        {
            weights[j]->down = added[i][j][0];
            weights[j]->up = added[i][j][1];
        }
    }
    nn->rank = rank;
    return true;
}

bool nn_lora(nn_t *nn, uint32_t rank)
{
    if (nn != NULL && nn->rng == NULL)
    {
        fprintf(stderr, "nn: nn_lora needs a random number generator\n");
        return false;
    }
    return nn_lora_add(nn, rank, nn ? nn->rng : NULL);
}

bool nn_lora_merge(nn_t *nn)
{
    if (nn == NULL || nn->failed || nn->rank == 0)
    {
        fprintf(stderr, "nn: there's nothing from nn_lora to merge\n");
        return false;
    }
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        nn_weights_t *weights[NN_LORA_WEIGHTS];
        nn_lora_weights(&nn->layers[i], weights);
        for (int j = 0; j < NN_LORA_WEIGHTS && weights[j]->down != NULL; j++)
        {
            // w += down . up
            uint32_t in = tensor_dim(weights[j]->w, 0), out = tensor_dim(weights[j]->w, 1);
            float *w = tensor_data(weights[j]->w);
            const float *down = tensor_data(weights[j]->down), *up = tensor_data(weights[j]->up);
            for (size_t a = 0; a < in; a++)
            {
                for (size_t r = 0; r < nn->rank; r++)
                {
                    for (size_t b = 0; b < out; b++)
                    {
                        w[a * out + b] += down[a * nn->rank + r] * up[r * out + b];
                    }
                }
            }
            weights[j]->down = weights[j]->up = NULL;
        }
    }
    nn->rank = 0;
    return true;
}

bool nn_lora_save(nn_t *nn, const char *path)
{
    if (nn == NULL || nn->failed || nn->rank == 0)
    {
        fprintf(stderr, "nn: there's nothing from nn_lora to save\n");
        return false;
    }
    tensor_pool_t *pool = tensor_pool_create(256 * 1024);
    tensor_gguf_t *file = pool ? tensor_gguf_create(pool) : NULL;
    bool ok = file != NULL && tensor_gguf_set_string(file, "general.architecture", NN_LORA_ARCHITECTURE) && tensor_gguf_set_uint32(file, NN_LORA_ARCHITECTURE ".rank", nn->rank);
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        char name[NN_NAME_SIZE];
        nn_param_t params[NN_LAYER_PARAMS];
        size_t count = nn_layer_params(&nn->layers[i], params);
        for (size_t j = 0; j < count; j++)
        {
            ok = ok && (params[j].type != NN_ADDED || tensor_gguf_add(file, nn_name(name, "", i, params[j].name), params[j].t));
        }
    }
    if (!ok)
    {
        fprintf(stderr, "nn: out of memory\n");
    }
    ok = ok && tensor_gguf_write(file, path);
    tensor_pool_destroy(pool);
    return ok;
}

bool nn_lora_load(nn_t *nn, const char *path)
{
    if (!nn_can_lora(nn))
    {
        return false;
    }
    FILE *f = fopen(path, "rb");
    long size = f && fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (f != NULL)
    {
        fclose(f);
    }
    tensor_pool_t *pool = size >= 0 ? tensor_pool_create((size_t)size + 256 * 1024) : NULL;
    tensor_gguf_t *file = pool ? tensor_gguf_read(pool, path) : NULL;
    const char *architecture = file ? tensor_gguf_get_string(file, "general.architecture") : NULL;
    uint32_t rank = 0;
    bool ok = architecture != NULL && strcmp(architecture, NN_LORA_ARCHITECTURE) == 0 && tensor_gguf_get_uint32(file, NN_LORA_ARCHITECTURE ".rank", &rank);
    if (!ok)
    {
        fprintf(stderr, "nn: can't read %s, or it wasn't saved by nn_lora_save\n", path);
    }

    // Check all of it before changing the network
    for (uint32_t i = 0; ok && i < nn->nlayers; i++)
    {
        static const char *names[] = {"query.down", "query.up", "value.down", "value.up"};
        uint32_t in = nn->layers[i].type == NN_TRANSFORMER ? tensor_dim(nn->layers[i].block.query.w, 0) : 0;
        for (int j = 0; ok && in > 0 && j < 4; j++)
        {
            char name[NN_NAME_SIZE];
            tensor_t *t = tensor_gguf_get(file, nn_name(name, "", i, names[j]));
            ok = t != NULL && tensor_dtype(t) == TENSOR_FLOAT32 && tensor_ndims(t) == 2 && tensor_dim(t, 0) == (j % 2 ? rank : in) && tensor_dim(t, 1) == (j % 2 ? in : rank);
            if (!ok)
            {
                fprintf(stderr, "nn: %s is missing, or has the wrong shape or type\n", name);
            }
        }
    }
    ok = ok && nn_lora_add(nn, rank, NULL);
    for (uint32_t i = 0; ok && i < nn->nlayers; i++)
    {
        char name[NN_NAME_SIZE];
        nn_param_t params[NN_LAYER_PARAMS];
        size_t count = nn_layer_params(&nn->layers[i], params);
        for (size_t j = 0; j < count; j++)
        {
            if (params[j].type == NN_ADDED)
            {
                memcpy(tensor_data(params[j].t), tensor_data(tensor_gguf_get(file, nn_name(name, "", i, params[j].name))), tensor_nelems(params[j].t) * sizeof(float));
            }
        }
    }
    tensor_pool_destroy(pool);
    return ok;
}
