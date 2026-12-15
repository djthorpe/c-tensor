#ifndef MNIST_H
#define MNIST_H

#include <tensor/tensor.h>

#define MNIST_SIZE 28    // Images are 28x28 pixels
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

#endif
