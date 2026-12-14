// Classify Iris flowers by species from four measurements.
//
// 150 real flowers, three species. 120 are used for training and 30 are held
// back, so we can see how the network does on flowers it has never seen.
//
// The network outputs three scores ("logits") per flower, one per species.
// Training uses cross-entropy loss; softmax turns the scores into
// probabilities for the printout.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>
#include "iris.h"

#define HIDDEN 8
#define STEPS 1000
#define LEARNING_RATE 0.5f

// Every fifth flower is held back for testing: 10 of each species
#define IS_TEST(i) ((i) % 5 == 4)
#define NTEST (IRIS_FLOWERS / 5)
#define NTRAIN (IRIS_FLOWERS - NTEST)

// Fraction of rows whose highest logit is the right species
static float accuracy(tensor_pool_t *pool, tensor_t *logits, tensor_t *labels)
{
    tensor_t *predicted = tensor_argmax(pool, logits);
    if (predicted == NULL)
    {
        return 0;
    }
    uint32_t n = tensor_nelems(labels), right = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        right += tensor_data_int32(predicted)[i] == tensor_data_int32(labels)[i];
    }
    return (float)right / n;
}

int main(void)
{
    tensor_pool_t *params = tensor_pool_create(256 * 1024);
    tensor_pool_t *step = tensor_pool_create(256 * 1024);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);

    // Split the flowers into training and test sets
    float train_x[NTRAIN][IRIS_FEATURES], test_x[NTEST][IRIS_FEATURES];
    int32_t train_y[NTRAIN], test_y[NTEST];
    for (int i = 0, ntrain = 0, ntest = 0; i < IRIS_FLOWERS; i++)
    {
        const iris_flower_t *f = &iris_flowers[i];
        float *row = IS_TEST(i) ? test_x[ntest] : train_x[ntrain];
        for (int j = 0; j < IRIS_FEATURES; j++)
        {
            row[j] = f->features[j];
        }
        if (IS_TEST(i))
            test_y[ntest++] = f->species;
        else
            train_y[ntrain++] = f->species;
    }

    // Standardise each measurement to mean 0 and standard deviation 1, using
    // the training set's figures. Petal width (0.1-2.5 cm) and sepal length
    // (4.3-7.9 cm) then start on an equal footing.
    float mean[IRIS_FEATURES], stddev[IRIS_FEATURES];
    for (int j = 0; j < IRIS_FEATURES; j++)
    {
        float sum = 0, sumsq = 0;
        for (int i = 0; i < NTRAIN; i++)
        {
            sum += train_x[i][j];
            sumsq += train_x[i][j] * train_x[i][j];
        }
        mean[j] = sum / NTRAIN;
        stddev[j] = sqrtf(sumsq / NTRAIN - mean[j] * mean[j]);
        for (int i = 0; i < NTRAIN; i++)
            train_x[i][j] = (train_x[i][j] - mean[j]) / stddev[j];
        for (int i = 0; i < NTEST; i++)
            test_x[i][j] = (test_x[i][j] - mean[j]) / stddev[j];
    }

    tensor_t *x = tensor_mat(params, NTRAIN, IRIS_FEATURES, &train_x[0][0]);
    tensor_t *y = tensor_create_int32(params, (uint32_t[]){NTRAIN, 0}, train_y);
    tensor_t *tx = tensor_mat(params, NTEST, IRIS_FEATURES, &test_x[0][0]);
    tensor_t *ty = tensor_create_int32(params, (uint32_t[]){NTEST, 0}, test_y);

    // 4 measurements -> 8 hidden units -> 3 species scores. No activation on
    // the last layer: cross-entropy wants raw logits.
    nn_t *net = nn_create(params, rng);
    nn_linear(net, IRIS_FEATURES, HIDDEN);
    nn_tanh(net);
    nn_linear(net, HIDDEN, IRIS_SPECIES);
    printf("Network:\n");
    nn_print(net);
    printf("\n");

    for (int i = 0; i <= STEPS; i++)
    {
        tensor_pool_zero(step);
        tensor_t *logits = nn_forward(step, net, x);
        tensor_t *loss = tensor_cross_entropy(step, logits, y);
        if (!tensor_backward(loss))
        {
            fprintf(stderr, "training failed\n");
            return EXIT_FAILURE;
        }
        nn_sgd(net, LEARNING_RATE);

        if (i % 100 == 0)
        {
            float train_acc = accuracy(step, logits, y);
            float test_acc = accuracy(step, nn_forward(step, net, tx), ty);
            printf("step %4d  loss %.4f  train %5.1f%%  test %5.1f%%\n", i, tensor_item(loss), 100 * train_acc, 100 * test_acc);
        }
    }

    // The test flowers, with the network's probabilities for each species
    tensor_pool_zero(step);
    tensor_t *logits = nn_forward(step, net, tx);
    tensor_t *probs = tensor_softmax(step, logits);
    tensor_t *predicted = tensor_argmax(step, logits);
    float test_acc = accuracy(step, logits, ty);

    printf("\nTest flowers (cm):\n");
    printf("%5s %5s %5s %5s  %-11s  %6s %6s %6s\n", "sepal", "", "petal", "", "", "", "", "");
    printf("%5s %5s %5s %5s  %-11s  %6s %6s %6s\n", "len", "wid", "len", "wid", "species", "set", "vers", "virg");
    for (int i = 0; i < NTEST; i++)
    {
        const iris_flower_t *f = &iris_flowers[i * 5 + 4];
        const float *p = tensor_data(probs) + i * IRIS_SPECIES;
        int best = tensor_data_int32(predicted)[i];
        printf("%5.1f %5.1f %5.1f %5.1f  %-11s ", f->features[0], f->features[1], f->features[2], f->features[3], iris_species[f->species]);
        for (int s = 0; s < IRIS_SPECIES; s++)
        {
            printf(" %5.1f%%", 100 * p[s]);
        }
        printf("%s\n", best == f->species ? "" : "  <- wrong");
    }
    printf("\nTest accuracy: %.1f%%\n", 100 * test_acc);

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);

    // Fail if the network learned badly, so CI notices
    return test_acc >= 0.9f ? EXIT_SUCCESS : EXIT_FAILURE;
}
