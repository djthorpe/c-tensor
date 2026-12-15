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
};

typedef struct
{
    nn_layer_type_t type;
    tensor_t *w; // NN_LINEAR, NN_CONV2D and NN_EMBEDDING
    tensor_t *b; // NN_LINEAR and NN_CONV2D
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

// List every weight and bias, and return how many there are: none if the
// network failed to build
static size_t nn_params(nn_t *nn, tensor_t *params[2 * NN_MAX_LAYERS])
{
    size_t n = 0;
    if (nn == NULL || nn->failed)
    {
        return 0;
    }
    for (uint32_t i = 0; i < nn->nlayers; i++)
    {
        if (nn->layers[i].w != NULL)
        {
            params[n++] = nn->layers[i].w;
            if (nn->layers[i].b != NULL)
            {
                params[n++] = nn->layers[i].b;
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
    layer->w = nn_param(nn, "weight", (uint32_t[]){in, out, 0}, stddev);
    layer->b = nn_param(nn, "bias", (uint32_t[]){out, 0}, 0);
    if (layer->w == NULL || layer->b == NULL)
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
    layer->w = nn_param(nn, "weight", (uint32_t[]){count, size, 0}, 1.0f);
    layer->length = length;
    if (layer->w == NULL)
    {
        nn->failed = true;
        return;
    }
    nn->width = size * length;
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
    layer->w = nn_param(nn, "weight", (uint32_t[]){size, size, in, out, 0}, stddev);
    layer->b = nn_param(nn, "bias", (uint32_t[]){out, 0}, 0);
    if (layer->w == NULL || layer->b == NULL)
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

static tensor_t *nn_run(tensor_pool_t *pool, nn_t *nn, tensor_t *x, bool training)
{
    if (nn == NULL || nn->failed)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < nn->nlayers && x != NULL; i++)
    {
        nn_layer_t *layer = &nn->layers[i];
        switch (layer->type)
        {
        case NN_LINEAR:
            x = tensor_add(pool, tensor_matmul(pool, x, layer->w), layer->b);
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
            x = tensor_reshape(pool, tensor_gather(pool, layer->w, x), (uint32_t[]){tensor_dim(x, 0), layer->length * tensor_dim(layer->w, 1), 0});
            break;
        case NN_CONV2D:
            x = tensor_add(pool, tensor_conv2d(pool, x, layer->w), layer->b);
            break;
        case NN_MAXPOOL2D:
            x = tensor_maxpool2d(pool, x, layer->size);
            break;
        case NN_FLATTEN:
            x = tensor_reshape(pool, x, (uint32_t[]){tensor_dim(x, 0), tensor_nelems(x) / tensor_dim(x, 0), 0});
            break;
        case NN_LAYER_TYPES:
            break;
        }
    }
    return x;
}

tensor_t *nn_forward(tensor_pool_t *pool, nn_t *nn, tensor_t *x)
{
    return nn_run(pool, nn, x, false);
}

tensor_t *nn_forward_train(tensor_pool_t *pool, nn_t *nn, tensor_t *x)
{
    return nn_run(pool, nn, x, true);
}

void nn_sgd(nn_t *nn, float lr)
{
    tensor_t *params[2 * NN_MAX_LAYERS];
    tensor_sgd(params, nn_params(nn, params), lr);
}

bool nn_momentum(nn_t *nn, float lr, float beta)
{
    tensor_t *params[2 * NN_MAX_LAYERS];
    size_t nparams = nn_params(nn, params);
    return nparams > 0 && tensor_momentum(params, nparams, lr, beta);
}

bool nn_adam(nn_t *nn, float lr)
{
    tensor_t *params[2 * NN_MAX_LAYERS];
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
        if (nn->layers[i].w != NULL)
        {
            tensor_weight_decay(&nn->layers[i].w, 1, lr, decay);
        }
    }
}

tensor_t *nn_weight(nn_t *nn, uint32_t layer)
{
    return nn != NULL && layer < nn->nlayers ? nn->layers[layer].w : NULL;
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
        switch (layer->type)
        {
        case NN_LINEAR:
            if (layer->w == NULL || layer->b == NULL)
            {
                printf("  linear   (out of memory)\n");
                break;
            }
            printf("  linear   %u -> %u\n", tensor_dim(layer->w, 0), tensor_dim(layer->w, 1));
            nparams += tensor_nelems(layer->w) + tensor_nelems(layer->b);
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
            if (layer->w == NULL || layer->b == NULL)
            {
                printf("  conv2d   (out of memory)\n");
                break;
            }
            printf("  conv2d   %u -> %u, %ux%u\n", tensor_dim(layer->w, 2), tensor_dim(layer->w, 3), tensor_dim(layer->w, 0), tensor_dim(layer->w, 1));
            nparams += tensor_nelems(layer->w) + tensor_nelems(layer->b);
            break;
        case NN_EMBEDDING:
            if (layer->w == NULL)
            {
                printf("  embed    (out of memory)\n");
                break;
            }
            printf("  embed    %u of %u, x %u\n", tensor_dim(layer->w, 0), tensor_dim(layer->w, 1), layer->length);
            nparams += tensor_nelems(layer->w);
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
        if (layer->w != NULL)
        {
            ok = ok && tensor_gguf_add(file, nn_name(name, "", i, "weight"), layer->w);
        }
        if (layer->b != NULL)
        {
            ok = ok && tensor_gguf_add(file, nn_name(name, "", i, "bias"), layer->b);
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
    uint8_t ndims = found == NN_LINEAR || found == NN_EMBEDDING ? 2 : found == NN_CONV2D ? 4 : 0;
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
