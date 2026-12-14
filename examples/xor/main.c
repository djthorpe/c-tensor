// Train a small neural network to compute XOR.
//
// XOR can't be computed by a single layer (no straight line separates its
// 1s from its 0s), so this needs a hidden layer:
//
//   hidden = tanh(x . W1 + b1)          x [4,2]  W1 [2,4]  b1 [4]
//   y      = sigmoid(hidden . W2 + b2)  W2 [4,1] b2 [1]
//   loss   = mean((y - target)^2)
//
// Each step runs the network forward, backpropagates the loss to get the
// gradient of every weight, and moves each weight a little downhill.

#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>

#define HIDDEN 4
#define STEPS 5000
#define LEARNING_RATE 1.0f

static const float inputs[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
static const float targets[4][1] = {{0}, {1}, {1}, {0}};

int main(void)
{
    // Parameters live for the whole run, and each step's tensors in a pool
    // that is reset after the step
    tensor_pool_t *params = tensor_pool_create(64 * 1024);
    tensor_pool_t *step = tensor_pool_create(64 * 1024);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);

    tensor_t *x = tensor_mat(params, 4, 2, &inputs[0][0]);
    tensor_t *target = tensor_mat(params, 4, 1, &targets[0][0]);

    // Small random weights, zero biases
    tensor_t *w1 = tensor_param(params, tensor_randn(params, rng, (uint32_t[]){2, HIDDEN, 0}, 1.0f));
    tensor_t *b1 = tensor_param(params, tensor_vec(params, HIDDEN, NULL));
    tensor_t *w2 = tensor_param(params, tensor_randn(params, rng, (uint32_t[]){HIDDEN, 1, 0}, 1.0f));
    tensor_t *b2 = tensor_param(params, tensor_vec(params, 1, NULL));
    tensor_t *all[] = {w1, b1, w2, b2};
    if (!w1 || !b1 || !w2 || !b2 || !x || !target)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    tensor_t *y = NULL;
    for (int i = 0; i <= STEPS; i++)
    {
        tensor_pool_zero(step);

        // Forward
        tensor_t *hidden = tensor_tanh(step, tensor_add(step, tensor_matmul(step, x, w1), b1));
        y = tensor_sigmoid(step, tensor_add(step, tensor_matmul(step, hidden, w2), b2));
        tensor_t *diff = tensor_sub(step, y, target);
        tensor_t *loss = tensor_mean(step, tensor_mul(step, diff, diff));

        // Backward, then update
        if (!tensor_backward(loss))
        {
            fprintf(stderr, "backward failed\n");
            return EXIT_FAILURE;
        }
        tensor_sgd(all, 4, LEARNING_RATE);

        if (i % 500 == 0)
        {
            printf("step %5d  loss %.6f\n", i, tensor_item(loss));
        }
    }

    // y is from the last step, before its update
    printf("\n");
    for (int i = 0; i < 4; i++)
    {
        printf("%g xor %g = %.3f  (want %g)\n", inputs[i][0], inputs[i][1], tensor_data(y)[i], targets[i][0]);
    }

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
