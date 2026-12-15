#include <stdio.h>
#include <math.h>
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
} nn_layer_type_t;

typedef struct
{
    nn_layer_type_t type;
    tensor_t *w; // NN_LINEAR and NN_CONV2D
    tensor_t *b;
    float p;          // NN_DROPOUT only
    uint32_t size;    // NN_MAXPOOL2D only
    uint32_t dims[3]; // NN_IMAGE only: rows, cols, channels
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
            params[n++] = nn->layers[i].b;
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
    layer->w = tensor_param(nn->pool, tensor_randn(nn->pool, nn->rng, (uint32_t[]){in, out, 0}, stddev));
    layer->b = tensor_param(nn->pool, tensor_vec(nn->pool, out, NULL));
    if (layer->w == NULL || layer->b == NULL)
    {
        nn->failed = true;
        return;
    }
    nn->width = out;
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
    layer->w = tensor_param(nn->pool, tensor_randn(nn->pool, nn->rng, (uint32_t[]){size, size, in, out, 0}, stddev));
    layer->b = tensor_param(nn->pool, tensor_vec(nn->pool, out, NULL));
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
        case NN_CONV2D:
            x = tensor_add(pool, tensor_conv2d(pool, x, layer->w), layer->b);
            break;
        case NN_MAXPOOL2D:
            x = tensor_maxpool2d(pool, x, layer->size);
            break;
        case NN_FLATTEN:
            x = tensor_reshape(pool, x, (uint32_t[]){tensor_dim(x, 0), tensor_nelems(x) / tensor_dim(x, 0), 0});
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
        case NN_MAXPOOL2D:
            printf("  maxpool  %ux%u\n", layer->size, layer->size);
            break;
        case NN_FLATTEN:
            printf("  flatten\n");
            break;
        }
    }
    printf("  %u parameters%s\n", nparams, nn->failed ? " (failed to build)" : "");
}
