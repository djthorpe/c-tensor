// The smallest network: one weight and one bias, which learn the line that's closest to some
// points. They're the height of a plant, in centimetres, measured each week:
//
//   height = week x weight + bias

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>

#define POINTS 5
#define STEPS 100
#define LEARNING_RATE 0.1f

static const float weeks[POINTS] = {0, 1, 2, 3, 4};
static const float heights[POINTS] = {2.1f, 2.4f, 3.2f, 3.3f, 4.1f};

// Learn the line, with or without a bias, and print how it goes
static bool learn(bool with_bias)
{
    // The weight and the bias are kept, and each step's tensors are in a pool of their own,
    // which is emptied before the next
    tensor_pool_t *params = tensor_pool_create(64 * 1024);
    tensor_pool_t *step = tensor_pool_create(64 * 1024);

    tensor_t *x = tensor_mat(params, POINTS, 1, weeks);
    tensor_t *target = tensor_mat(params, POINTS, 1, heights);

    // Both start at zero, so the line is flat, along the bottom
    tensor_t *weight = tensor_param(params, tensor_vec(params, 1, NULL));
    tensor_t *bias = tensor_param(params, tensor_vec(params, 1, NULL));
    tensor_t *all[] = {weight, bias};

    for (int i = 0; i <= STEPS; i++)
    {
        tensor_pool_zero(step);

        // What it says for each week, and how far that is from the measurements
        tensor_t *y = tensor_mul(step, x, weight);
        if (with_bias)
        {
            y = tensor_add(step, y, bias);
        }
        tensor_t *loss = tensor_mse(step, y, target);

        // Which way to change the weight and the bias
        if (!tensor_backward(loss))
        {
            fprintf(stderr, "backward failed\n");
            return false;
        }
        if (i < 3 || i == 10 || i == 20 || i == 50 || i == STEPS)
        {
            printf("step %3d  loss %.4f  weight %.3f  bias %.3f  gradients %.3f %.3f\n", i, tensor_item(loss),
                   tensor_item(weight), tensor_item(bias), tensor_grad(weight)[0], tensor_grad(bias)[0]);
        }

        // A small step that way. It sets the gradients back to zero for the next one.
        if (i < STEPS)
        {
            tensor_sgd(all, 2, LEARNING_RATE);
        }
    }
    printf("in week 10: %.2f cm\n", 10 * tensor_item(weight) + tensor_item(bias));

    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return true;
}

int main(void)
{
    if (!learn(true))
    {
        return EXIT_FAILURE;
    }
    printf("\nwithout a bias\n");
    return learn(false) ? EXIT_SUCCESS : EXIT_FAILURE;
}
