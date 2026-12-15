#ifndef MNIST_H
#define MNIST_H

#include <tensor/tensor.h>
#include <tensor/nn.h>

#define MNIST_SIZE 28    // Images are 28x28 pixels
#define MNIST_PIXELS (MNIST_SIZE * MNIST_SIZE)
#define MNIST_DIGITS 10  // 0 to 9

// Images and labels are loaded in pairs: row i of one goes with row i of the
// other
typedef struct
{
    tensor_t *images; // float32 [count,28,28], from 0 (background) to 1 (ink)
    tensor_t *labels; // int32 [count], the digit in each image
    uint32_t count;
} mnist_t;

/**
 * Load a set of images and labels
 *
 * @param pool        The pool to load into
 * @param dir         The directory with the unpacked files
 * @param name        "train" (60,000 images) or "t10k" (10,000)
 * @param set         Filled in on success
 * @return            false, after printing the reason, on error
 */
bool mnist_load(tensor_pool_t *pool, const char *dir, const char *name, mnist_t *set);

/**
 * Put the images in a random order, keeping each with its label
 */
void mnist_shuffle(mnist_t *set, tensor_math_rand_generator_t *rng);

/**
 * Return n images from start as rows of pixels, [n,784]. It's a view of the
 * set, so no pixels are copied.
 */
tensor_t *mnist_batch(tensor_pool_t *pool, mnist_t *set, uint32_t start, uint32_t n);

/**
 * Return the fraction of images whose highest logit is the right digit. Resets
 * the pool.
 */
float mnist_accuracy(tensor_pool_t *pool, nn_t *net, mnist_t *set);

/**
 * Draw image i with characters
 */
void mnist_draw(mnist_t *set, uint32_t i);

#endif
