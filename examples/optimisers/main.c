// Compare three ways of updating the weights: plain gradient descent (SGD),
// momentum and Adam.
//
// Three copies of one network start from the same weights and train on the
// same batches of MNIST digits. Only the optimiser differs. The network has
// three sigmoid layers, which makes it hard to train: see the README.

#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "../mnist/mnist.h"

#define HIDDEN 64
#define EPOCHS 3
#define BATCH 64

// Print the loss this often during the first epoch, averaged since last time
#define REPORT 100

enum
{
    SGD,
    MOMENTUM,
    ADAM,
    OPTIMISERS,
};

static const char *names[OPTIMISERS] = {"SGD", "momentum", "Adam"};

// Each was the best overall of several tried
static const float learning_rates[OPTIMISERS] = {2.0f, 2.0f, 0.003f};

static nn_t *build(tensor_pool_t *pool)
{
    // The same seed each time gives the same starting weights
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    nn_t *net = nn_create(pool, rng);
    nn_linear(net, MNIST_PIXELS, HIDDEN);
    nn_sigmoid(net);
    nn_linear(net, HIDDEN, HIDDEN);
    nn_sigmoid(net);
    nn_linear(net, HIDDEN, HIDDEN);
    nn_sigmoid(net);
    nn_linear(net, HIDDEN, MNIST_DIGITS);
    return net;
}

static bool update(nn_t *net, int optimiser)
{
    float lr = learning_rates[optimiser];
    switch (optimiser)
    {
    case MOMENTUM:
        return nn_momentum(net, lr, 0.9f);
    case ADAM:
        return nn_adam(net, lr);
    default:
        nn_sgd(net, lr);
        return true;
    }
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        fprintf(stderr, "usage: %s <directory of MNIST files>\n", argv[0]);
        return EXIT_FAILURE;
    }

    tensor_pool_t *data = tensor_pool_create(256 * 1024 * 1024);
    tensor_pool_t *params = tensor_pool_create(8 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create(8 * 1024 * 1024);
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

    nn_t *nets[OPTIMISERS];
    for (int o = 0; o < OPTIMISERS; o++)
    {
        nets[o] = build(params);
    }
    printf("Network:\n");
    nn_print(nets[0]);

    printf("\n%-14s", "Loss");
    for (int o = 0; o < OPTIMISERS; o++)
    {
        printf("  %8s", names[o]);
    }
    printf("\n%-14s", "learning rate");
    for (int o = 0; o < OPTIMISERS; o++)
    {
        printf("  %8g", learning_rates[o]);
    }
    printf("\n");

    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 2);
    uint32_t steps = train.count / BATCH;
    float acc[OPTIMISERS] = {0};
    for (int epoch = 1; epoch <= EPOCHS; epoch++)
    {
        mnist_shuffle(&train, rng);

        float recent[OPTIMISERS] = {0}, total[OPTIMISERS] = {0};
        for (uint32_t i = 0; i < steps; i++)
        {
            for (int o = 0; o < OPTIMISERS; o++)
            {
                tensor_pool_zero(step);
                tensor_t *logits = nn_forward(step, nets[o], mnist_batch(step, &train, i * BATCH, BATCH));
                tensor_t *labels = tensor_slice(step, train.labels, i * BATCH, BATCH);
                tensor_t *loss = tensor_cross_entropy(step, logits, labels);
                if (!tensor_backward(loss) || !update(nets[o], o))
                {
                    fprintf(stderr, "training failed\n");
                    return EXIT_FAILURE;
                }
                recent[o] += tensor_item(loss);
                total[o] += tensor_item(loss);
            }
            if (epoch == 1 && (i + 1) % REPORT == 0)
            {
                printf("step %-9u", i + 1);
                for (int o = 0; o < OPTIMISERS; o++)
                {
                    printf("  %8.4f", recent[o] / REPORT);
                    recent[o] = 0;
                }
                printf("\n");
            }
        }

        printf("epoch %d loss  ", epoch);
        for (int o = 0; o < OPTIMISERS; o++)
        {
            printf("  %8.4f", total[o] / steps);
        }
        printf("\nepoch %d test  ", epoch);
        for (int o = 0; o < OPTIMISERS; o++)
        {
            acc[o] = mnist_accuracy(step, nets[o], &test);
            printf("  %7.2f%%", 100 * acc[o]);
        }
        printf("\n");
        fflush(stdout);
    }

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);

    // Fail if any of them learned badly, so CI notices
    for (int o = 0; o < OPTIMISERS; o++)
    {
        if (acc[o] < 0.9f)
        {
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
