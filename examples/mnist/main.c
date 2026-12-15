// Recognise handwritten digits: 28x28 pixel images of 0 to 9.
//
// There are 60,000 training images, too many to use all at once on every
// step. Instead each step trains on a small batch, and the training set is
// shuffled before every pass over it (an "epoch"), so the batches differ.

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "mnist.h"

#define HIDDEN 128
#define EPOCHS 5
#define BATCH 64
#define LEARNING_RATE 0.1f

// How many wrong answers to draw at the end
#define SHOW 3

// Draw an image with characters. They're about twice as tall as they are
// wide, so each stands for two pixels, one above the other.
static void draw(const float *pixels)
{
    const char shades[] = " .:+#@";
    for (int y = 0; y < MNIST_SIZE; y += 2)
    {
        printf("  ");
        for (int x = 0; x < MNIST_SIZE; x++)
        {
            float ink = (pixels[y * MNIST_SIZE + x] + pixels[(y + 1) * MNIST_SIZE + x]) / 2;
            putchar(shades[(int)(ink * 5 + 0.5f)]);
        }
        printf("\n");
    }
}

// Draw one test image, with the network's answer and how sure it is
static void show(tensor_pool_t *pool, nn_t *net, mnist_t *set, uint32_t i)
{
    tensor_pool_zero(pool);
    tensor_t *logits = nn_forward(pool, net, mnist_batch(pool, set, i, 1));
    tensor_t *probs = tensor_softmax(pool, logits);
    tensor_t *predicted = tensor_argmax(pool, logits);
    if (probs == NULL || predicted == NULL)
    {
        return;
    }
    int32_t label = tensor_data_int32(set->labels)[i], answer = tensor_data_int32(predicted)[0];
    printf("\nTest image %u is a %d. The network says %d (%.1f%%)", i, label, answer, 100 * tensor_data(probs)[answer]);
    if (answer != label)
    {
        printf(", and gives %d %.1f%%", label, 100 * tensor_data(probs)[label]);
    }
    printf("\n");
    draw(tensor_data(set->images) + (size_t)i * MNIST_PIXELS);
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "usage: %s <directory of MNIST files>\n", argv[0]);
        return EXIT_FAILURE;
    }

    // 70,000 images of 784 floats are about 220 MB
    tensor_pool_t *data = tensor_pool_create(256 * 1024 * 1024);
    tensor_pool_t *params = tensor_pool_create(4 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create(8 * 1024 * 1024);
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
    printf("%u training images, %u test images\n\n", train.count, test.count);

    // 784 pixels -> 128 hidden units -> 10 digit scores
    nn_t *net = nn_create(params, rng);
    nn_linear(net, MNIST_PIXELS, HIDDEN);
    nn_relu(net);
    nn_linear(net, HIDDEN, MNIST_DIGITS);
    printf("Network:\n");
    nn_print(net);
    printf("\n");

    float test_acc = 0;
    for (int epoch = 1; epoch <= EPOCHS; epoch++)
    {
        clock_t start = clock();
        mnist_shuffle(&train, rng);

        // The images left over after the last whole batch are skipped. The
        // next shuffle gives them another chance.
        float total = 0;
        uint32_t steps = train.count / BATCH;
        for (uint32_t i = 0; i < steps; i++)
        {
            tensor_pool_zero(step);
            tensor_t *logits = nn_forward(step, net, mnist_batch(step, &train, i * BATCH, BATCH));
            tensor_t *labels = tensor_slice(step, train.labels, i * BATCH, BATCH);
            tensor_t *loss = tensor_cross_entropy(step, logits, labels);
            if (!tensor_backward(loss))
            {
                fprintf(stderr, "training failed\n");
                return EXIT_FAILURE;
            }
            nn_sgd(net, LEARNING_RATE);
            total += tensor_item(loss);
        }
        double seconds = (double)(clock() - start) / CLOCKS_PER_SEC;

        test_acc = mnist_accuracy(step, net, &test);
        printf("epoch %d  loss %.4f  test %5.2f%%  (%u steps, %.1fs)\n", epoch, total / steps, 100 * test_acc, steps, seconds);
        fflush(stdout);
    }

    // The first test image, then the first few the network gets wrong
    show(step, net, &test, 0);
    for (uint32_t i = 0, shown = 0; i < test.count && shown < SHOW; i++)
    {
        tensor_pool_zero(step);
        tensor_t *predicted = tensor_argmax(step, nn_forward(step, net, mnist_batch(step, &test, i, 1)));
        if (predicted != NULL && tensor_data_int32(predicted)[0] != tensor_data_int32(test.labels)[i])
        {
            show(step, net, &test, i);
            shown++;
        }
    }
    printf("\nTest accuracy: %.2f%%\n", 100 * test_acc);

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);

    // Fail if the network learned badly, so CI notices
    return test_acc >= 0.96f ? EXIT_SUCCESS : EXIT_FAILURE;
}
