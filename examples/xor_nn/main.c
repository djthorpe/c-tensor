// Train a neural network to compute XOR, using the nn layer API.
//
// The same network as examples/xor, built from layers rather than by hand:
// see examples/xor/README.md for the graph nn_forward builds.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>

#define STEPS 5000
#define LEARNING_RATE 1.0f

static const float inputs[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
static const float targets[4][1] = {{0}, {1}, {1}, {0}};

int main(void)
{
    tensor_pool_t *params = tensor_pool_create(64 * 1024);
    tensor_pool_t *step = tensor_pool_create(64 * 1024);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);

    tensor_t *x = tensor_mat(params, 4, 2, &inputs[0][0]);
    tensor_t *target = tensor_mat(params, 4, 1, &targets[0][0]);

    // 2 inputs -> 4 hidden units -> 1 output
    nn_t *net = nn_create(params, rng);
    nn_linear(net, 2, 4);
    nn_tanh(net);
    nn_linear(net, 4, 1);
    nn_sigmoid(net);
    nn_print(net);

    tensor_t *y = NULL;
    for (int i = 0; i <= STEPS; i++)
    {
        tensor_pool_zero(step);
        y = nn_forward(step, net, x);
        tensor_t *loss = tensor_mse(step, y, target);
        if (!tensor_backward(loss))
        {
            fprintf(stderr, "training failed\n");
            return EXIT_FAILURE;
        }
        nn_sgd(net, LEARNING_RATE);

        if (i % 500 == 0)
        {
            printf("step %5d  loss %.6f\n", i, tensor_item(loss));
        }
    }

    // Exit with failure if any answer is wrong, so CI notices
    int wrong = 0;
    printf("\n");
    for (int i = 0; i < 4; i++)
    {
        float out = tensor_data(y)[i];
        printf("%g xor %g = %.3f  (want %g)\n", inputs[i][0], inputs[i][1], out, targets[i][0]);
        wrong += fabsf(out - targets[i][0]) >= 0.5f;
    }

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return wrong ? EXIT_FAILURE : EXIT_SUCCESS;
}
