// Recognise handwritten digits with a network trained earlier by train.c.
//
// Nothing here says what the network looks like: its layers come from the file,
// along with its weights.

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <tensor/tensor.h>
#include <tensor/gguf.h>
#include <tensor/nn.h>
#include "../mnist/mnist.h"

// How many test images to draw
#define SHOW 3

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        fprintf(stderr, "usage: %s <directory of MNIST files> <saved network>\n", argv[0]);
        return EXIT_FAILURE;
    }

    tensor_pool_t *data = tensor_pool_create(64 * 1024 * 1024);
    tensor_pool_t *params = tensor_pool_create(1024 * 1024);
    tensor_pool_t *step = tensor_pool_create(256 * 1024 * 1024);
    if (data == NULL || params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    // List what's in the file. Only for show: nn_load reads it again.
    tensor_gguf_t *file = tensor_gguf_read(step, argv[2]);
    if (file == NULL)
    {
        return EXIT_FAILURE;
    }
    printf("Contents of %s:\n", argv[2]);
    tensor_gguf_print(file);

    // There's no training here, so no random number generator is needed
    clock_t start = clock();
    nn_t *net = nn_load(params, NULL, argv[2]);
    if (net == NULL)
    {
        return EXIT_FAILURE;
    }
    printf("\nNetwork, loaded in %.2f ms:\n", 1000.0 * (clock() - start) / CLOCKS_PER_SEC);
    nn_print(net);

    mnist_t test;
    if (!mnist_load(data, argv[1], "t10k", &test))
    {
        return EXIT_FAILURE;
    }
    for (uint32_t i = 0; i < SHOW && i < test.count; i++)
    {
        tensor_pool_zero(step);
        tensor_t *probs = tensor_softmax(step, nn_forward(step, net, mnist_batch(step, &test, i, 1)));
        tensor_t *answer = tensor_argmax(step, probs);
        if (answer == NULL || tensor_nelems(probs) != MNIST_DIGITS)
        {
            fprintf(stderr, "%s isn't a network for recognising digits\n", argv[2]);
            return EXIT_FAILURE;
        }
        int32_t digit = tensor_data_int32(answer)[0];
        printf("\nThis is a %d (%.1f%%)\n", digit, 100 * tensor_data(probs)[digit]);
        mnist_draw(&test, i);
    }
    printf("\nAccuracy on all %u test images: %.2f%%\n", test.count, 100 * mnist_accuracy(step, net, &test));

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);
    return EXIT_SUCCESS;
}
