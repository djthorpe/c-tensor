// Recognise handwritten digits with a convolutional network, and compare it
// with the dense network from examples/mnist.
//
// Both train on the same batches with the same optimiser. Afterwards both are
// tested again with every digit moved a few pixels, which neither has seen.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "../mnist/mnist.h"

#define EPOCHS 4
#define BATCH 64
#define LEARNING_RATE 0.003f
#define MAX_SHIFT 5

enum
{
    DENSE,
    CONV,
    NETS,
};

// Every pixel connects to every hidden unit
static nn_t *build_dense(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *net = nn_create(pool, rng);
    nn_linear(net, MNIST_PIXELS, 128);
    nn_relu(net);
    nn_linear(net, 128, MNIST_DIGITS);
    return net;
}

// Small filters slide over the image. Each max pooling halves its size, so the
// second set of filters covers twice as much of the digit.
static nn_t *build_conv(tensor_pool_t *pool, tensor_math_rand_generator_t *rng)
{
    nn_t *net = nn_create(pool, rng);
    nn_image(net, MNIST_SIZE, MNIST_SIZE, 1);
    nn_conv2d(net, 1, 8, 3);
    nn_relu(net);
    nn_maxpool2d(net, 2); // 28x28 -> 14x14
    nn_conv2d(net, 8, 16, 3);
    nn_relu(net);
    nn_maxpool2d(net, 2); // 14x14 -> 7x7
    nn_flatten(net);
    nn_linear(net, 7 * 7 * 16, MNIST_DIGITS);
    return net;
}

// Copy a set of images with every digit moved dx pixels right and dy down.
// Anything moved past the edge is lost.
static void shift(mnist_t *from, mnist_t *to, int dx, int dy)
{
    const float *src = tensor_data(from->images);
    float *dst = tensor_data(to->images);
    memset(dst, 0, tensor_nelems(to->images) * sizeof(float));
    for (uint32_t i = 0; i < from->count; i++, src += MNIST_PIXELS, dst += MNIST_PIXELS)
    {
        for (int y = 0; y < MNIST_SIZE; y++)
        {
            for (int x = 0; x < MNIST_SIZE; x++)
            {
                int sy = y - dy, sx = x - dx;
                if (sy >= 0 && sy < MNIST_SIZE && sx >= 0 && sx < MNIST_SIZE)
                {
                    dst[y * MNIST_SIZE + x] = src[sy * MNIST_SIZE + sx];
                }
            }
        }
    }
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "usage: %s <directory of MNIST files>\n", argv[0]);
        return EXIT_FAILURE;
    }

    // The step pool is bigger than in the other examples: a convolution copies
    // out the patch around every pixel
    tensor_pool_t *data = tensor_pool_create(288 * 1024 * 1024);
    tensor_pool_t *params = tensor_pool_create(4 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create(256 * 1024 * 1024);
    if (data == NULL || params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);

    mnist_t train, test;
    if (!mnist_load(data, argv[1], "train", &train) || !mnist_load(data, argv[1], "t10k", &test))
    {
        return EXIT_FAILURE;
    }

    nn_t *nets[NETS];
    nets[DENSE] = build_dense(params, rng);
    nets[CONV] = build_conv(params, rng);
    printf("Dense network:\n");
    nn_print(nets[DENSE]);
    printf("\nConvolutional network:\n");
    nn_print(nets[CONV]);

    printf("\nTest accuracy       dense     conv\n");
    float acc[NETS] = {0};
    double seconds[NETS] = {0};
    for (int epoch = 1; epoch <= EPOCHS; epoch++)
    {
        mnist_shuffle(&train, rng);
        for (int n = 0; n < NETS; n++)
        {
            clock_t start = clock();
            for (uint32_t i = 0; i + BATCH <= train.count; i += BATCH)
            {
                tensor_pool_zero(step);
                tensor_t *logits = nn_forward_train(step, nets[n], mnist_batch(step, &train, i, BATCH));
                tensor_t *loss = tensor_cross_entropy(step, logits, tensor_slice(step, train.labels, i, BATCH));
                if (!tensor_backward(loss) || !nn_adam(nets[n], LEARNING_RATE))
                {
                    fprintf(stderr, "training failed\n");
                    return EXIT_FAILURE;
                }
            }
            seconds[n] += (double)(clock() - start) / CLOCKS_PER_SEC;
            acc[n] = mnist_accuracy(step, nets[n], &test);
        }
        printf("  epoch %d         %6.2f%%  %6.2f%%\n", epoch, 100 * acc[DENSE], 100 * acc[CONV]);
        fflush(stdout);
    }
    printf("  training time   %6.1fs  %6.1fs\n", seconds[DENSE], seconds[CONV]);

    // Move every test digit right, left, down and up, and average the four
    mnist_t moved = {
        .images = tensor_create(data, (uint32_t[]){test.count, MNIST_SIZE, MNIST_SIZE, 0}, NULL),
        .labels = test.labels,
        .count = test.count,
    };
    if (moved.images == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    printf("\nWith the digits moved\n");
    for (int by = 1; by <= MAX_SHIFT; by++)
    {
        const int directions[4][2] = {{by, 0}, {-by, 0}, {0, by}, {0, -by}};
        float mean[NETS] = {0};
        for (int d = 0; d < 4; d++)
        {
            shift(&test, &moved, directions[d][0], directions[d][1]);
            for (int n = 0; n < NETS; n++)
            {
                mean[n] += mnist_accuracy(step, nets[n], &moved) / 4;
            }
        }
        printf("  %d pixel%s        %6.2f%%  %6.2f%%\n", by, by == 1 ? " " : "s", 100 * mean[DENSE], 100 * mean[CONV]);
        fflush(stdout);
    }

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);

    // Fail if the convolutional network learned badly
    return acc[CONV] >= 0.98f && acc[CONV] > acc[DENSE] ? EXIT_SUCCESS : EXIT_FAILURE;
}
