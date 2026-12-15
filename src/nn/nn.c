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
    NN_DROPOUT,
    NN_IMAGE,
    NN_CONV2D,
    NN_MAXPOOL2D,
    NN_FLATTEN,
    NN_EMBEDDING,
    NN_RNN,
    NN_GRU,
    NN_LAYER_TYPES,
} nn_layer_type_t;

// What each is called in a saved file
static const char *nn_layer_names[NN_LAYER_TYPES] = {
    [NN_LINEAR] = "linear",
    [NN_TANH] = "tanh",
    [NN_SIGMOID] = "sigmoid",
    [NN_RELU] = "relu",
    [NN_DROPOUT] = "dropout",
    [NN_IMAGE] = "image",
    [NN_CONV2D] = "conv2d",
    [NN_MAXPOOL2D] = "maxpool2d",
    [NN_FLATTEN] = "flatten",
    [NN_EMBEDDING] = "embedding",
    [NN_RNN] = "rnn",
    [NN_GRU] = "gru",
};

// The weights for one sum: x . w + h . u + b. Those a layer doesn't use are
// NULL.
typedef struct
{
    tensor_t *w; // From the input. Every layer with parameters has this
    tensor_t *b; // Bias: all except NN_EMBEDDING
    tensor_t *u; // From the memory: NN_RNN and NN_GRU
} nn_weights_t;

typedef struct
{
    nn_layer_type_t type;
    nn_weights_t weights;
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

    // Set while loading: where the weights come from, in place of rng
    tensor_gguf_t *file;

    // Set when building fails
    bool failed;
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

// Make a parameter for the layer just added. Normally it starts with random
// values, or zeros if stddev is zero. While loading, it comes from the file.
static tensor_t *nn_param(nn_t *nn, const char *what, const uint32_t *dims, float stddev)
{
    tensor_t *t;
    if (nn->file != NULL)
    {
        char name[NN_NAME_SIZE];
        t = tensor_gguf_get(nn->file, nn_name(name, "", nn->nlayers - 1, what));
        bool ok = t != NULL && tensor_dtype(t) == TENSOR_FLOAT32;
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
    }
    else if (stddev > 0)
    {
        t = tensor_randn(nn->pool, nn->rng, dims, stddev);
    }
    else
    {
        t = tensor_create(nn->pool, dims, NULL);
    }
    return tensor_param(nn->pool, t);
}

// Something to train in a layer
typedef struct
{
    const char *name; // In a saved file, after layer.0.
    tensor_t *t;
    bool bias;
} nn_param_t;

// List the weights and biases of a layer, and return how many there are
#define NN_LAYER_PARAMS 9
static size_t nn_layer_params(const nn_layer_t *layer, nn_param_t params[NN_LAYER_PARAMS])
{
    const nn_param_t all[NN_LAYER_PARAMS] = {
        {"weight", layer->weights.w, false},
        {"bias", layer->weights.b, true},
        {"memory", layer->weights.u, false},
        {"keep.weight", layer->keep.w, false},
        {"keep.bias", layer->keep.b, true},
        {"keep.memory", layer->keep.u, false},
        {"reset.weight", layer->reset.w, false},
        {"reset.bias", layer->reset.b, true},
        {"reset.memory", layer->reset.u, false},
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

// List every weight and bias, and return how many there are: none if the
// network failed to build
#define NN_MAX_PARAMS (NN_LAYER_PARAMS * NN_MAX_LAYERS)
static size_t nn_params(nn_t *nn, tensor_t *params[NN_MAX_PARAMS])
{
    size_t n = 0;
    if (nn == NULL || nn->failed)
    {
        return 0;
    }
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        nn_param_t layer[NN_LAYER_PARAMS];
        size_t count = nn_layer_params(&nn->layers[i], layer);
        for (size_t j = 0; j < count; j++)
        {
            params[n++] = layer[j].t;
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

// Run every layer. The state is NULL when there's no memory to keep.
static tensor_t *nn_run(tensor_pool_t *pool, nn_t *nn, tensor_t *x, nn_state_t *state, bool training)
{
    if (nn == NULL || nn->failed)
    {
        return NULL;
    }
    // The state only changes if every layer works
    nn_state_t next = state ? *state : (nn_state_t){0};
    for (uint32_t i = 0; i < nn->nlayers && x != NULL; i++)
    {
        nn_layer_t *layer = &nn->layers[i];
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

tensor_t *nn_forward(tensor_pool_t *pool, nn_t *nn, tensor_t *x)
{
    return nn_run(pool, nn, x, NULL, false);
}

tensor_t *nn_forward_train(tensor_pool_t *pool, nn_t *nn, tensor_t *x)
{
    return nn_run(pool, nn, x, NULL, true);
}

tensor_t *nn_forward_step(tensor_pool_t *pool, nn_t *nn, tensor_t *x, nn_state_t *state)
{
    return nn_run(pool, nn, x, state, false);
}

tensor_t *nn_forward_step_train(tensor_pool_t *pool, nn_t *nn, tensor_t *x, nn_state_t *state)
{
    return nn_run(pool, nn, x, state, true);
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
    if (nn == NULL || nn->failed)
    {
        return;
    }
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        nn_param_t params[NN_LAYER_PARAMS];
        size_t count = nn_layer_params(&nn->layers[i], params);
        for (size_t j = 0; j < count; j++)
        {
            if (!params[j].bias)
            {
                tensor_weight_decay(&params[j].t, 1, lr, decay);
            }
        }
    }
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

bool nn_save(nn_t *nn, const char *path)
{
    if (nn == NULL || nn->failed)
    {
        fprintf(stderr, "nn: can't save a network which failed to build\n");
        return false;
    }

    // The weights aren't copied, so this only needs room for the names
    tensor_pool_t *pool = tensor_pool_create(64 * 1024);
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
            ok = ok && tensor_gguf_add(file, nn_name(name, "", i, params[j].name), params[j].t);
        }
        if (layer->type == NN_EMBEDDING)
        {
            ok = ok && tensor_gguf_set_uint32(file, nn_name(name, NN_PREFIX, i, "length"), layer->length);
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
    if (!ok)
    {
        fprintf(stderr, "nn: out of memory\n");
    }
    ok = ok && tensor_gguf_write(file, path);
    tensor_pool_destroy(pool);
    return ok;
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

    tensor_t *w = tensor_gguf_get(nn->file, nn_name(name, "", nn->nlayers, "weight"));
    uint8_t ndims = found == NN_LINEAR || found == NN_EMBEDDING || found == NN_RNN || found == NN_GRU ? 2 : found == NN_CONV2D ? 4 : 0;
    if (ndims > 0 && (w == NULL || tensor_ndims(w) != ndims))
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
    case NN_LAYER_TYPES:
        break;
    }
}

nn_t *nn_load(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path)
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
