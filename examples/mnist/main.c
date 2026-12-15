// Recognise handwritten digits: 28x28 pixel images of 0 to 9.
//
// There are 60,000 training images, too many to use all at once on every
// step. Instead each step trains on a small batch, and the training set is
// shuffled before every pass over it (an "epoch"), so the batches differ.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "mnist.h"

#define PIXELS (MNIST_SIZE * MNIST_SIZE)
#define HIDDEN 128
#define EPOCHS 5
#define BATCH 64
#define TEST_BATCH 500
#define LEARNING_RATE 0.1f

// How many wrong answers to draw at the end
#define SHOW 3

// Swap two blocks of memory of up to one image
static void swap(void *a, void *b, size_t size)
{
    float tmp[PIXELS];
    memcpy(tmp, a, size);
    memcpy(a, b, size);
    memcpy(b, tmp, size);
}

// Put the images in a random order, keeping each with its label: swap each
// one with a random one at or before it
static void shuffle(mnist_t *set, tensor_math_rand_generator_t *rng)
{
    float *x = tensor_data(set->images);
    int32_t *y = tensor_data_int32(set->labels);
    for (uint32_t i = set->count - 1; i > 0; i--)
    {
        uint32_t j = (uint32_t)(tensor_math_rand_uint64(rng) % (i + 1));
        if (i != j)
        {
            swap(x + (size_t)i * PIXELS, x + (size_t)j * PIXELS, PIXELS * sizeof(float));
            swap(y + i, y + j, sizeof(int32_t));
        }
    }
}

// Run the network on n images from start. Both the slice and the reshape are
// views, so no pixels are copied.
static tensor_t *forward(tensor_pool_t *pool, nn_t *net, mnist_t *set, uint32_t start, uint32_t n)
{
    tensor_t *images = tensor_slice(pool, set->images, start, n);          // [n,28,28]
    tensor_t *x = tensor_reshape(pool, images, (uint32_t[]){n, PIXELS, 0}); // [n,784]
    return nn_forward(pool, net, x);
}

// Fraction of images whose highest logit is the right digit
static float accuracy(tensor_pool_t *pool, nn_t *net, mnist_t *set)
{
    uint32_t right = 0;
    for (uint32_t i = 0; i < set->count; i += TEST_BATCH)
    {
        uint32_t n = set->count - i < TEST_BATCH ? set->count - i : TEST_BATCH;
        tensor_pool_zero(pool);
        tensor_t *predicted = tensor_argmax(pool, forward(pool, net, set, i, n));
        if (predicted == NULL)
        {
            return 0;
        }
        for (uint32_t j = 0; j < n; j++)
        {
            right += tensor_data_int32(predicted)[j] == tensor_data_int32(set->labels)[i + j];
        }
    }
    return (float)right / set->count;
}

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
    tensor_t *logits = forward(pool, net, set, i, 1);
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
    draw(tensor_data(set->images) + (size_t)i * PIXELS);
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
    nn_linear(net, PIXELS, HIDDEN);
    nn_relu(net);
    nn_linear(net, HIDDEN, MNIST_DIGITS);
    printf("Network:\n");
    nn_print(net);
    printf("\n");

    float test_acc = 0;
    for (int epoch = 1; epoch <= EPOCHS; epoch++)
    {
        clock_t start = clock();
        shuffle(&train, rng);

        // The images left over after the last whole batch are skipped. The
        // next shuffle gives them another chance.
        float total = 0;
        uint32_t steps = train.count / BATCH;
        for (uint32_t i = 0; i < steps; i++)
        {
            tensor_pool_zero(step);
            tensor_t *logits = forward(step, net, &train, i * BATCH, BATCH);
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

        test_acc = accuracy(step, net, &test);
        printf("epoch %d  loss %.4f  test %5.2f%%  (%u steps, %.1fs)\n", epoch, total / steps, 100 * test_acc, steps, seconds);
        fflush(stdout);
    }

    // The first test image, then the first few the network gets wrong
    show(step, net, &test, 0);
    for (uint32_t i = 0, shown = 0; i < test.count && shown < SHOW; i++)
    {
        tensor_pool_zero(step);
        tensor_t *predicted = tensor_argmax(step, forward(step, net, &test, i, 1));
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
