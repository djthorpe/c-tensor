// Sliding a small filter over a picture, to find the edges in it, and then shrinking what it
// found. After that, the filter is learned instead of written by hand.

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>

#define SIDE 8    // The picture is 8 x 8 pixels
#define SIZE 3    // and a filter is 3 x 3
#define FILTERS 2
#define STEPS 100
#define LEARNING_RATE 0.5f

static const char picture[] =
    "........"
    ".#..#..."
    ".#..#..."
    ".####..."
    "....#..."
    "....#..."
    "....#..."
    "........";

// Print one channel of an image, with a row of numbers for each row of pixels
static void print_channel(const char *name, tensor_t *image, uint32_t channel, int digits)
{
    uint32_t rows = tensor_dim(image, 1), cols = tensor_dim(image, 2), channels = tensor_dim(image, 3);
    printf("%s\n", name);
    for (uint32_t i = 0; i < rows * cols; i++)
    {
        // Without this, a tiny number below zero is -0.00
        float x = tensor_data(image)[i * channels + channel];
        printf("%*.*f%s", digits ? 6 : 3, digits, fabsf(x) < 0.005f ? 0 : x, (i + 1) % cols ? "" : "\n");
    }
}

// Learn a filter from a picture and what should come out, starting with a filter of zeros
static bool learn(tensor_pool_t *params, tensor_pool_t *step, tensor_t *image, tensor_t *target)
{
    tensor_t *filter = tensor_param(params, tensor_create(params, (uint32_t[]){SIZE, SIZE, 1, 1, 0}, NULL));
    for (uint32_t i = 0; i <= STEPS; i++)
    {
        tensor_pool_zero(step);
        tensor_t *loss = tensor_mse(step, tensor_conv2d(step, image, filter), target);
        if (!tensor_backward(loss))
        {
            fprintf(stderr, "backward failed\n");
            return false;
        }
        if (i == 0 || i == 1 || i == 10 || i == STEPS)
        {
            printf("step %3u  loss %.4f\n", i, tensor_item(loss));
        }
        if (i < STEPS)
        {
            tensor_sgd(&filter, 1, LEARNING_RATE);
        }
    }
    print_channel("\nthe learned filter", tensor_reshape(step, filter, (uint32_t[]){1, SIZE, SIZE, 1, 0}), 0, 2);
    return true;
}

int main(void)
{
    tensor_pool_t *params = tensor_pool_create(64 * 1024);
    tensor_pool_t *pool = tensor_pool_create(256 * 1024);

    // One picture, with one number for each pixel: 1 for ink, and 0 for paper
    float pixels[SIDE * SIDE];
    for (uint32_t i = 0; i < SIDE * SIDE; i++)
    {
        pixels[i] = picture[i] == '#' ? 1 : 0;
        printf(" %c%s", picture[i], (i + 1) % SIDE ? "" : "\n");
    }
    tensor_t *image = tensor_create(params, (uint32_t[]){1, SIDE, SIDE, 1, 0}, pixels);

    // Two filters, one in each row: the first for upright edges, and the second for flat ones.
    // Then a column for each, which is what they need to be.
    const float values[] = {
        -1, 0,  1,  -1, 0, 1, -1, 0, 1, //
        -1, -1, -1, 0,  0, 0, 1,  1, 1,
    };
    tensor_t *weights = tensor_transpose(pool, tensor_mat(pool, FILTERS, SIZE * SIZE, values), 0, 1);
    tensor_t *found = tensor_conv2d(pool, image, tensor_reshape(pool, weights, (uint32_t[]){SIZE, SIZE, 1, FILTERS, 0}));
    print_channel("\nupright edges", found, 0, 0);
    print_channel("\nflat edges", found, 1, 0);

    // The same for one pixel: the patch around it, times each filter
    const uint32_t row = 2, col = 3;
    tensor_t *patch = tensor_slice(pool, tensor_unfold(pool, image, SIZE), row * SIDE + col, 1);
    print_channel("\nthe patch around row 2, column 3", tensor_reshape(pool, patch, (uint32_t[]){1, SIZE, SIZE, 1, 0}), 0, 0);
    tensor_t *sums = tensor_matmul(pool, patch, weights);
    printf("times each filter: %.0f and %.0f\n", tensor_data(sums)[0], tensor_data(sums)[1]);

    // Keep what's above zero, then the largest in each 2 x 2 block
    tensor_t *smaller = tensor_maxpool2d(pool, tensor_relu(pool, found), 2);
    print_channel("\nupright edges, smaller", smaller, 0, 0);
    print_channel("\nflat edges, smaller", smaller, 1, 0);

    // The first filter again, from only the picture and the edges
    float edges[SIDE * SIDE];
    for (uint32_t i = 0; i < SIDE * SIDE; i++)
    {
        edges[i] = tensor_data(found)[i * FILTERS];
    }
    printf("\nlearning the first filter\n");
    if (!learn(params, pool, image, tensor_create(params, (uint32_t[]){1, SIDE, SIDE, 1, 0}, edges)))
    {
        return EXIT_FAILURE;
    }

    tensor_pool_destroy(pool);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
