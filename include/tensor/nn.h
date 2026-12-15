#ifndef TENSOR_NN_H
#define TENSOR_NN_H

#include <stdbool.h>
#include <stdint.h>
#include "tensor.h"
#include "gguf.h"

///////////////////////////////////////////////////////////////////////////////
// A NETWORK OF LAYERS
//
// A small convenience layer, built only on the public tensor functions. A
// network is a list of layers applied in order; it owns its parameters, so
// training doesn't need to track each weight and bias by hand.
//
// Building a network can fail (pool full, or a layer's input size not
// matching the previous layer's output). Rather than check each call, check
// once: nn_forward returns NULL for a network that failed to build.

// Maximum number of layers in a network
#define NN_MAX_LAYERS 16

// Opaque network
typedef struct nn_instance nn_t;

/**
 * Create an empty network
 *
 * @param pool        The pool for the network and its parameters. It must
 *                    last as long as the network.
 * @param rng         Random number generator, to set the initial weights and
 *                    for dropout while training. The network keeps using it,
 *                    so it must last as long as the network too.
 * @return            The network, or NULL if the pool is full
 */
nn_t *nn_create(tensor_pool_t *pool, tensor_math_rand_generator_t *rng);

/**
 * Add a fully-connected layer: y = x . W + b
 *
 * W [in,out] starts with small random values (normal, with standard
 * deviation 1/sqrt(in), so the outputs start at a similar scale to the
 * inputs). b [out] starts at zero.
 */
void nn_linear(nn_t *nn, uint32_t in, uint32_t out);

/**
 * Look up each number in the input in a table of count rows, each of size
 * values, which are trained along with the rest of the network. Goes first.
 *
 * The input is int32 [batch, length], each from 0 to count - 1. The rows for
 * one example are joined end to end, so the output is [batch, length * size].
 * See tensor_gather.
 */
void nn_embedding(nn_t *nn, uint32_t count, uint32_t size, uint32_t length);

/**
 * Treat each row of the input as an image, [batch, rows, cols, channels]. Goes
 * first, before any image layers.
 */
void nn_image(nn_t *nn, uint32_t rows, uint32_t cols, uint32_t channels);

/**
 * Add a convolution layer: out filters, each size x size pixels and covering
 * all the in channels, plus a bias for each filter. The image stays the same
 * size. See tensor_conv2d.
 */
void nn_conv2d(nn_t *nn, uint32_t in, uint32_t out, uint32_t size);

/**
 * Shrink the image to the largest value in each size x size block
 */
void nn_maxpool2d(nn_t *nn, uint32_t size);

/**
 * Turn each image back into a row, ready for nn_linear
 */
void nn_flatten(nn_t *nn);

/**
 * Add an activation layer, applied to each element
 */
void nn_tanh(nn_t *nn);
void nn_sigmoid(nn_t *nn);
void nn_relu(nn_t *nn);

/**
 * Add a dropout layer, usually after an activation: while training, each
 * output of the previous layer is set to zero with probability p. It only has
 * an effect in nn_forward_train. See tensor_dropout.
 */
void nn_dropout(nn_t *nn, float p);

/**
 * Run the network on a batch of inputs, to use it or to test it
 *
 * @param pool        The pool for this step's tensors
 * @param nn          The network
 * @param x           Inputs, one row per example: [batch, in]
 * @return            Outputs, [batch, out], or NULL on error
 */
tensor_t *nn_forward(tensor_pool_t *pool, nn_t *nn, tensor_t *x);

/**
 * The same, for a training step: dropout layers are switched on
 *
 * Without any dropout layers there's no difference between the two.
 */
tensor_t *nn_forward_train(tensor_pool_t *pool, nn_t *nn, tensor_t *x);

/**
 * Gradient descent step on every parameter of the network
 */
void nn_sgd(nn_t *nn, float lr);

/**
 * The same with momentum, or with Adam: see tensor_momentum and tensor_adam
 *
 * Both keep running averages in the network's pool, which needs room for one
 * more copy of the parameters for momentum and two for Adam.
 *
 * @return            false if the pool is full, or the network failed to build
 */
bool nn_momentum(nn_t *nn, float lr, float beta);
bool nn_adam(nn_t *nn, float lr);

/**
 * Pull every weight towards zero: see tensor_weight_decay. Call it once per
 * step, after tensor_backward and before the optimiser. Biases are left alone:
 * each only shifts one output, so they do little to help a network memorise.
 */
void nn_weight_decay(nn_t *nn, float lr, float decay);

/**
 * Return the weights of a layer, counting from zero in the order they were
 * added, or NULL if it has none
 */
tensor_t *nn_weight(nn_t *nn, uint32_t layer);

/**
 * Save a network to a GGUF file: its layers as metadata, and its weights and
 * biases as tensors named layer.0.weight, layer.0.bias and so on. What the
 * optimiser has stored isn't saved.
 *
 * @return            false, after printing the reason, on error
 */
bool nn_save(nn_t *nn, const char *path);

/**
 * Load a network saved by nn_save, layers and all
 *
 * @param pool        The pool for the network and its parameters. It must
 *                    last as long as the network.
 * @param rng         Random number generator for dropout, as nn_create. It can
 *                    be NULL if the network won't be trained any further.
 * @return            The network, or NULL, after printing the reason, on error
 */
nn_t *nn_load(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path);

/**
 * Print the layers and their shapes
 */
void nn_print(nn_t *nn);

#endif
