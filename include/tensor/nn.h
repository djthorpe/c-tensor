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
#define NN_MAX_LAYERS 40

// Opaque network
typedef struct nn_instance nn_t;

/**
 * Create an empty network
 *
 * To fill in the weights yourself, and only use the network, turn gradients off
 * for the pool first, with tensor_pool_use_grad. Then the weights start at zero,
 * and take half of the memory, as there's no room to train them.
 *
 * @param pool        The pool for the network and its parameters. It must
 *                    last as long as the network.
 * @param rng         Random number generator, to set the initial weights, for
 *                    dropout while training, and for nn_generate. The network keeps using it,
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
void nn_gelu(nn_t *nn);

/**
 * Add a dropout layer, usually after an activation: while training, each
 * output of the previous layer is set to zero with probability p. It only has
 * an effect in nn_forward_train. See tensor_dropout.
 */
void nn_dropout(nn_t *nn, float p);

/**
 * Add a recurrent layer, which has a memory of hidden values, h. Each step
 * turns the input and the memory into a new memory, which is also the output:
 *
 *     h' = tanh(x . W + h . U + b)
 *
 * W is [in,hidden] and U is [hidden,hidden], both starting with small random
 * values as in nn_linear. b [hidden] starts at zero. Run the network with
 * nn_forward_step.
 */
void nn_rnn(nn_t *nn, uint32_t in, uint32_t hidden);

/**
 * Add a gated recurrent unit (GRU): a recurrent layer which can leave parts of
 * its memory alone. It has two gates, with a value from 0 to 1 for each value
 * in the memory:
 *
 *     keep  = sigmoid(x . Wk + h . Uk + bk)
 *     reset = sigmoid(x . Wr + h . Ur + br)
 *     new   = tanh(x . W + (reset * h) . U + b)
 *     h'    = keep * h + (1 - keep) * new
 *
 * It has three times as many parameters as nn_rnn with the same sizes.
 */
void nn_gru(nn_t *nn, uint32_t in, uint32_t hidden);

/**
 * Read text, as tokens: numbers which each stand for a letter, a word or a
 * piece of one. Each token is looked up in a table of count rows, and the row
 * for its position, from a table of length rows, is added to it. Both tables
 * have rows of width values, and are trained. Goes first, usually followed by
 * nn_transformer.
 *
 * The input is int32 [batch, n], each from 0 to count - 1, where n is at most
 * length. Unlike nn_embedding the rows aren't joined, so the output is
 * [batch, n, width].
 */
void nn_tokens(nn_t *nn, uint32_t count, uint32_t width, uint32_t length);

/**
 * The same without the table of positions, for transformers which turn their queries
 * and keys instead: see nn_transformer_t. length is still the most tokens it can read
 * at once.
 */
void nn_tokens_only(nn_t *nn, uint32_t count, uint32_t width, uint32_t length);

/**
 * Add a transformer block, which takes and returns [batch, n, width]:
 *
 *     x = x + attention(layernorm(x))
 *     x = x + think(layernorm(x))
 *
 * With attention, each position looks back at itself and the ones before it,
 * never ahead. There are several heads, each looking for something different,
 * which share the width between them, so it has to divide by heads. To think,
 * each position goes through two linear layers by itself, with 4 * width values
 * and a relu in between. The layernorms have a scale and shift, as below.
 */
void nn_transformer(nn_t *nn, uint32_t width, uint32_t heads);

/**
 * The same, with some differences which other networks have. GPT-2 has both:
 *
 *     nn_transformer_with(net, 768, 12, NN_ATTENTION_BIAS | NN_THINK_GELU);
 */
#define NN_ATTENTION_BIAS 1u // Add a bias after each matrix in the attention
#define NN_THINK_GELU 2u     // Use gelu in place of relu: see tensor_gelu
#define NN_THINK_GATE 4u     // Think with a gate, as below
void nn_transformer_with(nn_t *nn, uint32_t width, uint32_t heads, uint32_t options);

/**
 * Everything about a transformer block which can differ. Only width and heads are
 * needed, and anything which is zero is as in nn_transformer.
 *
 * Networks since GPT-2 have most of these. This is a block of SmolLM2-135M:
 *
 *     nn_transformer_as(net, &(nn_transformer_t){.width = 576, .heads = 9, .shared = 3,
 *         .think = 1536, .turns = 100000, .rms = 1e-5f, .options = NN_THINK_GATE});
 */
typedef struct
{
    uint32_t width, heads;

    // How many heads of keys and values there are. With fewer of them than queries,
    // several heads of queries share each one. It has to divide heads.
    uint32_t shared;

    // How many values there are between the two linear layers which think
    uint32_t think;

    // Turn the queries and keys by an angle which depends on their position, with this
    // as the base: see tensor_turns. The network then needs no table of positions, so
    // start it with nn_tokens_only.
    float turns;

    // Use tensor_rmsnorm in place of tensor_layernorm, with this as epsilon. It has a
    // scale, and no shift.
    float rms;

    // With NN_THINK_GATE, there's a third matrix, whose output is multiplied in:
    //
    //     think2(silu(gate(x)) * think1(x))
    //
    // Then none of the three has a bias.
    uint32_t options;
} nn_transformer_t;
void nn_transformer_as(nn_t *nn, const nn_transformer_t *about);

/**
 * Bring each row to a mean of 0 and a variance of 1, then multiply by a scale
 * and add a shift, which are trained. Both have width values. See
 * tensor_layernorm.
 */
void nn_layernorm(nn_t *nn, uint32_t width);

/**
 * Bring the mean of the squares of each row to 1, then multiply by a scale, which is
 * trained. See tensor_rmsnorm.
 */
void nn_rmsnorm(nn_t *nn, uint32_t width, float epsilon);

/**
 * Score every token, by how alike the input is to its row in the table from
 * nn_tokens: each value is multiplied by the one in the row, and added up. Goes
 * last, in place of an nn_linear with as many outputs as there are tokens.
 *
 * The network has no weights for this layer, as it shares the table. That saves a
 * lot of memory when there are many tokens. In training, the gradients from both
 * uses are added together.
 *
 * It takes [batch, n, width], and returns [batch, n, count].
 */
void nn_scores(nn_t *nn);

/**
 * Run the network on a batch of inputs, to use it or to test it. A network with
 * recurrent layers needs nn_forward_step instead. The result has no gradients,
 * which saves about half of the memory: to train, use nn_forward_train.
 *
 * @param pool        The pool for this step's tensors
 * @param nn          The network
 * @param x           Inputs, one row per example: [batch, in], or int32
 *                    [batch, n] for a network starting with nn_tokens
 * @return            Outputs, [batch, out], or [batch, n, out] for a network
 *                    starting with nn_tokens. NULL on error.
 */
tensor_t *nn_forward(tensor_pool_t *pool, nn_t *nn, tensor_t *x);

/**
 * The same, for a training step: the result has gradients, for tensor_backward,
 * and dropout layers are switched on
 */
tensor_t *nn_forward_train(tensor_pool_t *pool, nn_t *nn, tensor_t *x);

/**
 * What a network with recurrent layers remembers between steps: h[i] is the
 * memory of layer i, [batch, hidden], counting from zero in the order the
 * layers were added. It's NULL for an empty memory (all zeros), and for layers
 * which don't have one.
 *
 * Start with an empty one for each new batch of sequences:
 *
 *     nn_state_t state = {0};
 */
typedef struct
{
    tensor_t *h[NN_MAX_LAYERS];
} nn_state_t;

/**
 * Run a network with recurrent layers on one step of a batch of sequences,
 * such as one character from each of several names
 *
 * Call it once for each step, with the same state. When training, the steps join
 * up into one graph, so tensor_backward on a loss at the end goes back through
 * them all.
 * The memory is in the step's pool, so it's lost when that's zeroed.
 *
 * @param pool        The pool for this step's tensors
 * @param nn          The network
 * @param x           Inputs for this step, one row per sequence: [batch, in]
 * @param state       The memory, replaced with the new one unless there's an
 *                    error
 * @return            Outputs for this step, [batch, out], or NULL on error
 */
tensor_t *nn_forward_step(tensor_pool_t *pool, nn_t *nn, tensor_t *x, nn_state_t *state);

/**
 * The same, for training: with gradients, and dropout layers switched on
 */
tensor_t *nn_forward_step_train(tensor_pool_t *pool, nn_t *nn, tensor_t *x, nn_state_t *state);

/**
 * What a network with transformers remembers of the tokens it has read: the keys
 * and values at every position, in every nn_transformer. See nn_generate.
 */
typedef struct nn_memory_instance nn_memory_t;

/**
 * Create an empty memory, with room for as many tokens as the network can read.
 * Make a new one if the network has been trained since, as what it remembers
 * would be out of date, or if layers have been added.
 *
 * @param pool        The pool for the memory. It must last as long as it's used.
 * @param nn          The network, which must start with nn_tokens
 * @return            The memory, or NULL on error
 */
nn_memory_t *nn_memory_create(tensor_pool_t *pool, nn_t *nn);

/**
 * Write text: carry on from some tokens, one at a time. The network reads all
 * the tokens so far, the next one is picked from its predictions by
 * tensor_pick, and that's added to the end, again and again.
 *
 * With a memory, it only reads the tokens which are new, which is much faster.
 * The result is the same, apart from small differences in rounding. The memory
 * can be used again, for the same text or another: anything at the start which
 * hasn't changed isn't read again.
 *
 * The network starts with nn_tokens, and ends with one output for each token
 * there is. It needs its random number generator.
 *
 * @param pool        A pool to work in, with room for the network to read max
 *                    tokens once. What it uses is freed again.
 * @param nn          The network
 * @param memory      From nn_memory_create, or NULL to read everything each time
 * @param tokens      The tokens to start from, at least one. The new ones are
 *                    written after them.
 * @param n           How many there are to start from
 * @param max         Stop when there are this many, including those. It can't
 *                    be more than the length given to nn_tokens, plus one.
 * @param end         Stop if this token is picked, without adding it. Use -1 if
 *                    there's no such token.
 * @param pick        How to pick each token: see tensor_pick_t. NULL always takes the
 *                    likeliest.
 * @return            How many tokens there are now, or zero on error
 */
uint32_t nn_generate(tensor_pool_t *pool, nn_t *nn, nn_memory_t *memory, int32_t *tokens, uint32_t n, uint32_t max, int32_t end, const tensor_pick_t *pick);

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
 * So are the scales and shifts of a layernorm.
 */
void nn_weight_decay(nn_t *nn, float lr, float decay);

/**
 * If the gradients of the whole network are too large, make them all smaller by
 * the same amount: see tensor_clip_grad. Call it after tensor_backward and
 * before the optimiser.
 *
 * @return            The size of the gradients before, or NAN if the network
 *                    failed to build
 */
float nn_clip_grad(nn_t *nn, float max);

/**
 * Set every gradient to zero, to ignore what tensor_backward found. The
 * optimisers do this themselves after each step.
 */
void nn_zero_grad(nn_t *nn);

/**
 * Return the weights of a layer, counting from zero in the order they were
 * added, or NULL if it has none, or is nn_transformer, nn_layernorm or nn_rmsnorm. For
 * nn_tokens, it's the table of tokens.
 */
tensor_t *nn_weight(nn_t *nn, uint32_t layer);

/**
 * Return any weight or bias of a layer by its name in a saved file, without the
 * number of the layer: "weight", "bias" or "query", for example. Use it to fill in
 * weights from somewhere else.
 *
 * @return            NULL if the layer has nothing with that name
 */
tensor_t *nn_find(nn_t *nn, uint32_t layer, const char *name);

/**
 * Save a network to a GGUF file: its layers as metadata, and its weights and
 * biases as tensors named layer.0.weight, layer.0.bias and so on. What the
 * optimiser has stored isn't saved.
 *
 * @return            false, after printing the reason, on error
 */
bool nn_save(nn_t *nn, const char *path);

/**
 * Save a trained network with its large weights packed, which makes the file
 * smaller: to half the size with TENSOR_FLOAT16, about a quarter with TENSOR_Q8,
 * or a seventh with TENSOR_Q4. The numbers are stored less precisely. See the
 * quantisation example.
 *
 * Biases and other small weights stay float32. So does a matrix whose rows
 * aren't a whole number of blocks, except with TENSOR_FLOAT16. With TENSOR_Q4, a
 * table shared with nn_scores is TENSOR_Q8, as scores need more precision.
 *
 * The network itself doesn't change. It can't be packed already: each time would
 * lose more, so always start from the original.
 *
 * @return            false, after printing the reason, on error
 */
bool nn_save_as(nn_t *nn, const char *path, tensor_dtype_t dtype);

/**
 * Load a network saved by nn_save or nn_save_as, layers and all. Packed weights
 * stay packed, so it takes less memory too, but it can't be trained: nn_adam and
 * the others fail, and nn_forward_train returns NULL. It's the same if gradients
 * are off for the pool: see nn_create.
 *
 * @param pool        The pool for the network and its parameters. It must
 *                    last as long as the network.
 * @param rng         Random number generator for dropout and nn_generate, as
 *                    nn_create. It can be NULL if neither will be used.
 * @return            The network, or NULL, after printing the reason, on error
 */
nn_t *nn_load(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path);

/**
 * The same, with any packed weights turned back into float32, to train the network
 * some more. What was lost by packing them stays lost, so this is best from
 * TENSOR_FLOAT16. The pool needs room for the file as well as the weights.
 */
nn_t *nn_load_unpacked(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path);

///////////////////////////////////////////////////////////////////////////////
// LORA
//
// A way to train a large network some more, without changing its weights. Beside the
// query and value of every nn_transformer, it adds two thin matrices, and only those
// are trained:
//
//     query = x . W + x . down . up + b
//
// down is [width, rank], and up is [rank, width]. With a small rank they have far
// fewer numbers than W, which is [width, width], so they need little memory to train,
// and little room to save.

/**
 * Add the matrices to a network which is only to be used: one built with gradients
 * turned off, as for nn_create. Afterwards it can be trained as usual, but only they
 * change. At first they make no difference, as up starts at zero.
 *
 * @param rank        How thin they are: 8, for example
 * @return            false, after printing the reason, on error
 */
bool nn_lora(nn_t *nn, uint32_t rank);

/**
 * Add what was trained to the network's own weights, w += down . up, and take the
 * matrices away. The network gives the same results, apart from rounding, and can be
 * saved with nn_save.
 */
bool nn_lora_merge(nn_t *nn);

/**
 * Save only the matrices which nn_lora added. They're no use without the network.
 */
bool nn_lora_save(nn_t *nn, const char *path);

/**
 * Add matrices saved by nn_lora_save to the network they were trained with, in place
 * of calling nn_lora
 *
 * @return            false, after printing the reason, on error. The network is as it
 *                    was.
 */
bool nn_lora_load(nn_t *nn, const char *path);

/**
 * Print the layers and their shapes
 */
void nn_print(nn_t *nn);

#endif
