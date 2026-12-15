// Train a network to recognise handwritten digits, and save it to a file.
//
// The convolutional network from examples/conv. main.c loads the file and uses
// the network.

#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "../mnist/mnist.h"

#define EPOCHS 2
#define BATCH 64
#define LEARNING_RATE 0.003f

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        fprintf(stderr, "usage: %s <directory of MNIST files> <file to save>\n", argv[0]);
        return EXIT_FAILURE;
    }

    tensor_pool_t *data = tensor_pool_create(256 * 1024 * 1024);
    tensor_pool_t *params = tensor_pool_create(1024 * 1024);
    tensor_pool_t *step = tensor_pool_create(256 * 1024 * 1024);
    if (data == NULL || params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    mnist_t train, test;
    if (!mnist_load(data, argv[1], "train", &train) || !mnist_load(data, argv[1], "t10k", &test))
    {
        return EXIT_FAILURE;
    }

    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);
    nn_t *net = nn_create(params, rng);
    nn_image(net, MNIST_SIZE, MNIST_SIZE, 1);
    nn_conv2d(net, 1, 8, 3);
    nn_relu(net);
    nn_maxpool2d(net, 2);
    nn_conv2d(net, 8, 16, 3);
    nn_relu(net);
    nn_maxpool2d(net, 2);
    nn_flatten(net);
    nn_linear(net, 7 * 7 * 16, MNIST_DIGITS);

    printf("Training:\n");
    for (int epoch = 1; epoch <= EPOCHS; epoch++)
    {
        mnist_shuffle(&train, rng);
        for (uint32_t i = 0; i + BATCH <= train.count; i += BATCH)
        {
            tensor_pool_zero(step);
            tensor_t *logits = nn_forward_train(step, net, mnist_batch(step, &train, i, BATCH));
            tensor_t *loss = tensor_cross_entropy(step, logits, tensor_slice(step, train.labels, i, BATCH));
            if (!tensor_backward(loss) || !nn_adam(net, LEARNING_RATE))
            {
                fprintf(stderr, "training failed\n");
                return EXIT_FAILURE;
            }
        }
        printf("  epoch %d  test accuracy %.2f%%\n", epoch, 100 * mnist_accuracy(step, net, &test));
        fflush(stdout);
    }

    if (!nn_save(net, argv[2]))
    {
        return EXIT_FAILURE;
    }
    printf("\nSaved %s\n", argv[2]);

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);
    return EXIT_SUCCESS;
}
