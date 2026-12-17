#ifndef TENSOR_TENSOR_H
#define TENSOR_TENSOR_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "base.h"
#include "math.h"

///////////////////////////////////////////////////////////////////////////////

// Maximum number of supported dimensions
#define TENSOR_MAX_DIMS 4

// Data types. Only float32 tensors take part in arithmetic and gradients.
// int32 tensors hold data that is used but never trained, such as class
// labels.
//
// The others are packed: they hold float32 numbers in less memory, and less
// precisely. See tensor_pack.
typedef enum
{
    TENSOR_FLOAT32 = 0,
    TENSOR_INT32,
    TENSOR_FLOAT16, // 2 bytes for each number
    TENSOR_Q8,      // 34 bytes for each block of 32: GGUF calls it Q8_0
    TENSOR_Q4,      // 18 bytes for each block of 32: GGUF calls it Q4_0
} tensor_dtype_t;

// How many numbers are in a block
#define TENSOR_BLOCK 32

// Opaque tensor
typedef struct tensor_instance tensor_t;

///////////////////////////////////////////////////////////////////////////////
// CREATE TENSORS
//
// Every function returns NULL when the pool is full or the arguments are
// wrong. Operations given a NULL input return NULL, so a whole expression can
// be checked once at the end.

/**
 * Create a tensor
 *
 * @param pool        The pool to allocate from
 * @param dims        The shape, terminated by a zero: (uint32_t[]){ 2, 3, 0 } is
 *                    a 2x3 matrix. NULL creates a scalar.
 * @param data        Initial values in row-major order, or NULL for zeros
 */
tensor_t *tensor_create(tensor_pool_t *pool, const uint32_t *dims, const float *data);

/**
 * Create an int32 tensor, as tensor_create
 */
tensor_t *tensor_create_int32(tensor_pool_t *pool, const uint32_t *dims, const int32_t *data);

/**
 * Create a scalar, a vector of n elements, or a rows x cols matrix
 */
tensor_t *tensor_scalar(tensor_pool_t *pool, float value);
tensor_t *tensor_vec(tensor_pool_t *pool, uint32_t n, const float *data);
tensor_t *tensor_mat(tensor_pool_t *pool, uint32_t rows, uint32_t cols, const float *data);

/**
 * Create a tensor of normally-distributed random values with mean zero
 */
tensor_t *tensor_randn(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const uint32_t *dims, float stddev);

/**
 * Make a packed copy of a float32 tensor, to use a trained network in less
 * memory. It can only be the second input to tensor_matmul, as a [k,m] matrix,
 * or the rows for tensor_gather, and can't be trained. To pack a whole network,
 * see nn_save_as.
 *
 * @param dtype       TENSOR_FLOAT16, TENSOR_Q8 or TENSOR_Q4. For the last two,
 *                    the last dimension has to be a multiple of TENSOR_BLOCK.
 */
tensor_t *tensor_pack(tensor_pool_t *pool, tensor_t *t, tensor_dtype_t dtype);

/**
 * Make a float32 copy of a packed tensor. The numbers are those which were
 * packed, as closely as they could be stored.
 */
tensor_t *tensor_unpack(tensor_pool_t *pool, tensor_t *t);

///////////////////////////////////////////////////////////////////////////////
// VIEWS
//
// A view is a tensor with its own shape, but which shares another tensor's
// values and gradients instead of copying them. Changing one changes the
// other. A view must not outlive the tensor it looks at.

/**
 * View n entries of the first dimension, from start: rows 64 to 127 of a
 * [60000,784] matrix is tensor_slice(pool, t, 64, 64), with shape [64,784]
 */
tensor_t *tensor_slice(tensor_pool_t *pool, tensor_t *t, uint32_t start, uint32_t n);

/**
 * View the same values with another shape, which must have the same number
 * of elements: [64,28,28] as [64,784]
 *
 * @param dims        The new shape, terminated by a zero
 */
tensor_t *tensor_reshape(tensor_pool_t *pool, tensor_t *t, const uint32_t *dims);

///////////////////////////////////////////////////////////////////////////////
// TENSOR INFORMATION

uint32_t tensor_id(tensor_t *t);
tensor_dtype_t tensor_dtype(tensor_t *t);
uint8_t tensor_ndims(tensor_t *t);
uint32_t tensor_dim(tensor_t *t, uint8_t i);
uint32_t tensor_nelems(tensor_t *t);

/**
 * Return how much memory the values take, in bytes, without any gradients
 */
size_t tensor_bytes(tensor_t *t);

/**
 * Return how much memory n values of a type take, in bytes. For TENSOR_Q8 and
 * TENSOR_Q4, n is a multiple of TENSOR_BLOCK.
 */
size_t tensor_dtype_bytes(tensor_dtype_t dtype, size_t n);

/**
 * Return the values, in row-major order, of a float32 or int32 tensor. Packed
 * tensors need tensor_unpack first. NULL if
 * it hasn't been run, or wasn't kept: see tensor_pool_lazy.
 */
float *tensor_data(tensor_t *t);
int32_t *tensor_data_int32(tensor_t *t);

/**
 * Return the gradients, the same shape as the values, or NULL when the
 * tensor doesn't take part in backpropagation
 */
float *tensor_grad(tensor_t *t);

/**
 * Return the value of a single-element tensor, or NAN if it has none
 */
float tensor_item(tensor_t *t);

/**
 * Print a tensor's shape and values (and gradients, if any) to stdout
 */
void tensor_print(const char *name, tensor_t *t);

///////////////////////////////////////////////////////////////////////////////
// OPERATIONS
//
// Each operation computes its result straight away, and remembers its inputs so
// tensor_backward can later push gradients back through it. The result is
// allocated from the given pool. To have them run later, all together, see
// tensor_pool_lazy.
//
// add, sub and mul are elementwise. b is either the same shape as a, or the
// same shape as a's trailing dimensions, in which case it repeats
// ("broadcasts"): adding a [3] bias to a [4,3] matrix adds it to every row.

tensor_t *tensor_add(tensor_pool_t *pool, tensor_t *a, tensor_t *b);
tensor_t *tensor_sub(tensor_pool_t *pool, tensor_t *a, tensor_t *b);
tensor_t *tensor_mul(tensor_pool_t *pool, tensor_t *a, tensor_t *b);

// Matrix multiply: a is [n,k], b is [k,m], the result is [n,m]
//
// Both can be batches of matrices, with the same dimensions in front: [32,n,k]
// and [32,k,m] give [32,n,m], multiplying each pair of matrices by itself. Or b
// can be a single matrix, which is used for the whole batch.
tensor_t *tensor_matmul(tensor_pool_t *pool, tensor_t *a, tensor_t *b);

// Multiply by the transpose of b: a is [n,k], b is [m,k], the result is [n,m].
// So each result is a row of a and a row of b, multiplied together and added up,
// which is large when they're alike. It's the same as tensor_transpose and then
// tensor_matmul, but b isn't copied. a can be a batch, and b is a single matrix.
tensor_t *tensor_matmul_t(tensor_pool_t *pool, tensor_t *a, tensor_t *b);

// Swap two dimensions, counting from zero: swapping 0 and 1 of a [2,3] matrix
// gives [3,2], with its rows as columns. The values are copied into their new
// order, so unlike tensor_reshape this isn't a view. Works on int32 too.
tensor_t *tensor_transpose(tensor_pool_t *pool, tensor_t *t, uint8_t i, uint8_t j);

// Look up rows of a matrix: for each int32 index in b, copy that row of a
// [rows, cols]. The result has the shape of b, with cols added at the end:
// looking up [32,3] indices in a [27,16] matrix gives [32,3,16]. Used to turn
// characters or words, as numbers, into rows of a matrix which can be trained.
tensor_t *tensor_gather(tensor_pool_t *pool, tensor_t *a, tensor_t *b);

// Images are [batch, rows, cols, channels]: a batch of 28x28 greyscale images is
// [batch,28,28,1]. A channel is one value per pixel, such as its brightness, or
// how strongly a filter responded there.

// Cut out the size x size patch around every position, each as one row of a
// matrix: [batch * rows * cols, size * size * channels]. The image is treated
// as having zeros beyond its edges, so there's a patch for every pixel. size
// must be odd, so that each patch has a centre.
tensor_t *tensor_unfold(tensor_pool_t *pool, tensor_t *x, uint32_t size);

// Convolution: slide filters over an image. Each output value is the sum of a
// patch times a filter, so the same small set of weights looks at every
// position. x is [batch, rows, cols, in] and w is [size, size, in, out], which
// is out filters. The result is [batch, rows, cols, out].
tensor_t *tensor_conv2d(tensor_pool_t *pool, tensor_t *x, tensor_t *w);

// Shrink an image by keeping only the largest value in each size x size block,
// for each channel: [batch, rows / size, cols / size, channels]. Rows and
// columns left over at the edges are ignored.
tensor_t *tensor_maxpool2d(tensor_pool_t *pool, tensor_t *x, uint32_t size);

// Activation functions, applied to each element
tensor_t *tensor_tanh(tensor_pool_t *pool, tensor_t *a);
tensor_t *tensor_sigmoid(tensor_pool_t *pool, tensor_t *a);
tensor_t *tensor_relu(tensor_pool_t *pool, tensor_t *a);

// Gaussian error linear unit: like relu, but with a smooth curve near zero instead
// of a corner, so that slightly negative values still count a little. This is the
// version GPT-2 uses, which works it out with tanh:
//
//     0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
tensor_t *tensor_gelu(tensor_pool_t *pool, tensor_t *a);

// Sigmoid linear unit: x * sigmoid(x). It has nearly the same shape as gelu, and is
// what most networks since GPT-2 use.
tensor_t *tensor_silu(tensor_pool_t *pool, tensor_t *a);

// Layer normalisation: shift and scale each row (the last dimension) to have
// mean 0 and variance 1. It keeps values at a sensible size in a network with
// many layers. Usually followed by mul and add, with a trainable scale and
// shift for each column.
tensor_t *tensor_layernorm(tensor_pool_t *pool, tensor_t *a);

// Root mean square normalisation: as tensor_layernorm, but each row is only scaled,
// not shifted, so that the mean of its squares is 1. It's less work, and about as
// good. epsilon is a small number, such as 1e-5, which is added to the mean of the
// squares so that a row of zeros doesn't divide by zero.
tensor_t *tensor_rmsnorm(tensor_pool_t *pool, tensor_t *a, float epsilon);

// Rotary positions: turn each row by an angle which depends on its position, so that
// multiplying two rows together depends on how far apart they are. Used for the
// queries and keys in attention, in place of adding something to the tokens.
//
// Each row is taken as pairs of numbers, and each pair as a point, which is turned
// around zero. The first pair turns by 1 radian for each position, and the others
// ever more slowly, down to nearly 1 / base.
//
// tensor_turns works out the angles, for n positions after the first before ones. It
// returns [n, size], with the cosine and sine for each pair. size must be even.
// tensor_rotate turns a, which is [..., n, size]. The angles can't be trained.
tensor_t *tensor_turns(tensor_pool_t *pool, uint32_t before, uint32_t n, uint32_t size, float base);
tensor_t *tensor_rotate(tensor_pool_t *pool, tensor_t *a, tensor_t *turns);

// Dropout, used only while training: set each element to zero with probability
// p (from 0 up to, but not including, 1), and multiply the rest by 1 / (1 - p)
// so the average stays the same. The choice is random and different every time.
tensor_t *tensor_dropout(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_t *a, float p);

// Reductions to a scalar
tensor_t *tensor_sum(tensor_pool_t *pool, tensor_t *a);
tensor_t *tensor_mean(tensor_pool_t *pool, tensor_t *a);

// Loss: mean squared error between a prediction and a target of the same
// shape, mean((y - target)^2). The same as building it from sub, mul and
// mean, but one operation with one backward step.
tensor_t *tensor_mse(tensor_pool_t *pool, tensor_t *y, tensor_t *target);

// Softmax along the last dimension: each row of scores ("logits") becomes
// probabilities, all positive and adding up to 1. p[i] = exp(z[i]) / sum exp(z)
tensor_t *tensor_softmax(tensor_pool_t *pool, tensor_t *logits);

// Loss for classification: logits [batch, classes] and int32 labels [batch],
// each a class index. The mean over the batch of -log(p[label]), where p is
// the softmax of that row. Softmax happens inside, so the network's last
// layer outputs raw logits.
//
// Rows with the label TENSOR_IGNORE are left out of the mean, and get no
// gradient. That's for padding, when a batch holds sequences of different
// lengths. If every row is left out, the loss is zero.
#define TENSOR_IGNORE -1
tensor_t *tensor_cross_entropy(tensor_pool_t *pool, tensor_t *logits, tensor_t *labels);

// How likely a whole answer is: logits [tokens, classes] and an int32 label for
// each token, as tensor_cross_entropy. The chance of all of it is the chance of
// each token multiplied together, which is far too small a number to store, so
// this is its log: log(p[label]) added up over the tokens. It's zero for an
// answer which is certain, and further below zero the less likely it is.
tensor_t *tensor_log_chance(tensor_pool_t *pool, tensor_t *logits, tensor_t *labels);

// Loss for learning which of two answers is better, called direct preference
// optimisation (DPO). better and worse are from tensor_log_chance. before is
// what better - worse was before any of this training, so only a change counts:
//
//     -log(sigmoid(beta * ((better - worse) - before)))
//
// It's log(2) at the start, and falls as the better answer gains on the worse
// one. beta is how soon that's enough: with a larger one, a smaller change is. It
// must be more than 0.
tensor_t *tensor_prefer(tensor_pool_t *pool, tensor_t *better, tensor_t *worse, float before, float beta);

// The index of the largest value in each row: [batch, classes] in, int32
// [batch] out. The predicted class. No gradient.
tensor_t *tensor_argmax(tensor_pool_t *pool, tensor_t *a);

// Pick an index from each row at random, where the softmax of the row gives the
// probability of each: [batch, classes] logits in, int32 [batch] out. The
// logits are divided by temperature first. 1 uses the probabilities as they
// are, lower makes the likely ones likelier still, and higher evens them out.
// 0 always picks the largest, as tensor_argmax. No gradient.
tensor_t *tensor_sample(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_t *logits, float temperature);

// How to pick the next token from a network's scores. Anything which is zero does
// nothing, so with all of them zero it's always the likeliest token. They're applied
// in this order.
#define TENSOR_PICK_RECENT 64
typedef struct
{
    // Leave out any token for which this returns false. It's called with data.
    bool (*allowed)(void *data, int32_t token);

    void *data;

    // Divide the chance of each token which is among the last TENSOR_PICK_RECENT by
    // this. 2 makes them half as likely, compared with the others.
    float repeat;

    // What to divide every score by: below 1 is more careful, and above 1 is more
    // adventurous. At 0 it's always the likeliest. See tensor_sample.
    float temperature;

    // A count: only pick from this many of the likeliest
    uint32_t top_k;

    // A probability, from 0 to 1: only pick from the fewest of the likeliest whose
    // chances add up to this. At 0.9, that's one or two when the network is sure, and
    // many when it isn't.
    float top_p;

    // Called with data and the token which was picked, for an allowed
    // which depends on those before
    void (*picked)(void *data, int32_t token);
} tensor_pick_t;

// Pick one token. logits is [1, classes], and tokens are the n which came before, for
// repeat. With a NULL pick, it's the likeliest. Returns -1 on error, or if there's
// nothing left to pick from.
int32_t tensor_pick(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, tensor_t *logits, const tensor_pick_t *pick, const int32_t *tokens, uint32_t n);

///////////////////////////////////////////////////////////////////////////////
// TRAINING

/**
 * Mark a tensor as a trainable parameter
 *
 * The tensor gets a gradient buffer, and every operation that uses it
 * records itself for backpropagation.
 *
 * @return            The tensor, or NULL if the pool is full
 */
tensor_t *tensor_param(tensor_pool_t *pool, tensor_t *t);

/**
 * Backpropagate from a scalar (usually the loss)
 *
 * Fills in d(loss)/d(t) in the grad of every tensor that loss depends on.
 * Gradients add up, so zero the parameters' gradients before each step.
 *
 * @return            false if loss is NULL, not a scalar, or has no gradient
 */
bool tensor_backward(tensor_t *loss);

/**
 * Run everything in the list of a lazy pool, forwards only: see tensor_pool_lazy.
 * Afterwards how the results were made is forgotten, so to train, use
 * tensor_backward instead, which runs everything by itself.
 *
 * @param t           The result to keep. It does nothing if it has already run.
 * @return            false if t is NULL, or the pool is full
 */
bool tensor_run(tensor_t *t);

/**
 * Keep another result, and its gradients, when the list is run. Call it before
 * tensor_run or tensor_backward.
 *
 * @return            The same tensor
 */
tensor_t *tensor_keep(tensor_t *t);

/**
 * Set a tensor's gradients to zero
 */
void tensor_zero_grad(tensor_t *t);

/**
 * Gradient descent: move each parameter a small step against its gradient,
 * param -= lr * grad, then zero the gradient
 */
void tensor_sgd(tensor_t **params, size_t nparams, float lr);

/**
 * Gradient descent with momentum: step along a running average of each
 * parameter's gradients rather than the latest one, then zero the gradient
 *
 *     m = beta * m + (1 - beta) * grad
 *     param -= lr * m
 *
 * Gradients which keep changing direction cancel out in the average, so a
 * larger lr stays stable. (Some libraries leave out the (1 - beta). Their lr is
 * then this one times (1 - beta).)
 *
 * The average is kept with the parameter, allocated from its pool the first
 * time. Use the same optimiser on a parameter throughout.
 *
 * @param beta        How much of the average to keep each step: 0.9 averages
 *                    over roughly the last 10 steps, 0 is plain tensor_sgd
 * @return            false if the pool is full, with no parameter changed
 */
bool tensor_momentum(tensor_t **params, size_t nparams, float lr, float beta);

/**
 * Adam: momentum, with a step size of its own for every parameter value, then
 * zero the gradient
 *
 *     m = 0.9 * m + 0.1 * grad              average gradient
 *     v = 0.999 * v + 0.001 * grad^2        average squared gradient
 *     param -= lr * m / sqrt(v)
 *
 * Dividing by the typical size of the gradient means each value moves by about
 * lr per step, whether its gradients are large or small. 0.001 is the usual lr.
 * Both averages start at zero, which is corrected for: see cpu_adam.
 *
 * @return            false if the pool is full, with no parameter changed
 */
bool tensor_adam(tensor_t **params, size_t nparams, float lr);

/**
 * Weight decay: pull each parameter towards zero, param -= lr * decay * param
 *
 * Call it once per step, after tensor_backward and before the optimiser, with
 * the same lr. The order matters: backpropagation needs the parameters as they
 * were in the forward pass, and decaying after the optimiser would shrink its
 * update too.
 *
 * In that order, with tensor_sgd it's the same as adding
 * (decay / 2) * sum(param^2) to the loss, known as an L2 penalty. With
 * tensor_adam it's known as AdamW.
 */
void tensor_weight_decay(tensor_t **params, size_t nparams, float lr, float decay);

/**
 * Gradient clipping: if the gradients are too large, make them all smaller by
 * the same amount. The step goes in the same direction, but isn't as long.
 *
 * Their size is the length of all of them together, as one long vector:
 * sqrt(sum(grad^2)). Call it after tensor_backward and before the optimiser.
 *
 * @param max         The largest size to allow
 * @return            The size before clipping. If it isn't a finite number then
 *                    training has gone wrong, and the gradients are left alone.
 */
float tensor_clip_grad(tensor_t **params, size_t nparams, float max);

#endif
