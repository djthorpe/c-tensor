// See a network overfit, and two ways of holding it back: weight decay and
// dropout.
//
// The training set is only 1000 handwritten digits, and 200 of them have the
// wrong label. A network with 100,000 parameters has plenty of room to
// memorise all of them, mistakes included. Four copies of one network start
// from the same weights and train on the same batches, and are then tested on
// 10,000 digits they haven't seen.

#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "../mnist/mnist.h"

#define TRAIN 1000
#define WRONG 200
#define HIDDEN 128
#define EPOCHS 100
#define BATCH 50
#define LEARNING_RATE 0.1f

// The strengths were chosen by trying several on training images which aren't
// used here, rather than on the test images
#define NETS 4
static const struct
{
    const char *name;
    float decay;
    float dropout;
} setups[NETS] = {
    {"plain", 0, 0},
    {"decay", 0.03f, 0},
    {"dropout", 0, 0.7f},
    {"both", 0.03f, 0.5f},
};

static nn_t *build(tensor_pool_t *pool, float dropout)
{
    // The same seed each time gives the same starting weights
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    nn_t *net = nn_create(pool, rng);
    nn_linear(net, MNIST_PIXELS, HIDDEN);
    nn_relu(net);
    if (dropout > 0)
    {
        nn_dropout(net, dropout);
    }
    nn_linear(net, HIDDEN, MNIST_DIGITS);
    return net;
}

static bool train_step(tensor_pool_t *pool, nn_t *net, float decay, mnist_t *set, uint32_t start)
{
    tensor_pool_zero(pool);
    // Dropout is on here. mnist_accuracy uses nn_forward, where it's off.
    tensor_t *logits = nn_forward_train(pool, net, mnist_batch(pool, set, start, BATCH));
    tensor_t *loss = tensor_cross_entropy(pool, logits, tensor_slice(pool, set->labels, start, BATCH));
    if (!tensor_backward(loss))
    {
        return false;
    }
    nn_weight_decay(net, LEARNING_RATE, decay);
    nn_sgd(net, LEARNING_RATE);
    return true;
}

static void print_row(const char *name, const float *values)
{
    printf("%-20s", name);
    for (int i = 0; i < NETS; i++)
    {
        printf("  %6.1f%%", 100 * values[i]);
    }
    printf("\n");
    fflush(stdout);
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

    mnist_t all, test;
    if (!mnist_load(data, argv[1], "train", &all) || !mnist_load(data, argv[1], "t10k", &test))
    {
        return EXIT_FAILURE;
    }

    if (all.count < TRAIN)
    {
        fprintf(stderr, "need at least %d training images, but there are %u\n", TRAIN, all.count);
        return EXIT_FAILURE;
    }

    // Take copies of the first 1000, since they're about to be changed and
    // shuffled
    mnist_t train = {
        .images = tensor_create(data, (uint32_t[]){TRAIN, MNIST_SIZE, MNIST_SIZE, 0}, tensor_data(all.images)),
        .labels = tensor_create_int32(data, (uint32_t[]){TRAIN, 0}, tensor_data_int32(all.labels)),
        .count = TRAIN,
    };
    if (train.images == NULL || train.labels == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    // Change the first 200 labels to one of the other nine digits
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 2);
    int32_t *labels = tensor_data_int32(train.labels);
    for (int i = 0; i < WRONG; i++)
    {
        labels[i] = (labels[i] + 1 + (int32_t)(tensor_math_rand_uint64(rng) % 9)) % MNIST_DIGITS;
    }

    // Keep those images with their wrong labels, to see how many are learned
    mnist_t wrong = {
        .images = tensor_slice(data, all.images, 0, WRONG),
        .labels = tensor_create_int32(data, (uint32_t[]){WRONG, 0}, labels),
        .count = WRONG,
    };
    if (wrong.images == NULL || wrong.labels == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    nn_t *nets[NETS];
    for (int n = 0; n < NETS; n++)
    {
        nets[n] = build(params, setups[n].dropout);
    }
    printf("Network (with dropout):\n");
    nn_print(nets[NETS - 1]);

    printf("\n%-20s", "");
    for (int n = 0; n < NETS; n++)
    {
        printf("  %7s", setups[n].name);
    }
    printf("\n%-20s", "weight decay");
    for (int n = 0; n < NETS; n++)
    {
        printf("  %7g", setups[n].decay);
    }
    printf("\n%-20s", "dropout");
    for (int n = 0; n < NETS; n++)
    {
        printf("  %7g", setups[n].dropout);
    }
    printf("\n\nTest accuracy\n");

    float test_acc[NETS];
    for (int epoch = 1; epoch <= EPOCHS; epoch++)
    {
        mnist_shuffle(&train, rng);
        for (uint32_t i = 0; i + BATCH <= TRAIN; i += BATCH)
        {
            for (int n = 0; n < NETS; n++)
            {
                if (!train_step(step, nets[n], setups[n].decay, &train, i))
                {
                    fprintf(stderr, "training failed\n");
                    return EXIT_FAILURE;
                }
            }
        }
        if (epoch == 5 || epoch % 10 == 0)
        {
            char name[32];
            snprintf(name, sizeof(name), "  epoch %d", epoch);
            for (int n = 0; n < NETS; n++)
            {
                test_acc[n] = mnist_accuracy(step, nets[n], &test);
            }
            print_row(name, test_acc);
        }
    }

    float train_acc[NETS], wrong_acc[NETS];
    for (int n = 0; n < NETS; n++)
    {
        train_acc[n] = mnist_accuracy(step, nets[n], &train);
        wrong_acc[n] = mnist_accuracy(step, nets[n], &wrong);
    }
    printf("\nAt the end\n");
    print_row("  training accuracy", train_acc);
    print_row("  mistakes learned", wrong_acc);
    print_row("  test accuracy", test_acc);

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);

    // Fail if any of them doesn't clearly beat the plain network, so CI notices
    for (int n = 1; n < NETS; n++)
    {
        if (test_acc[n] < test_acc[0] + 0.03f)
        {
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
