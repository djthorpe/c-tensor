// What goes between the layers of a network, so that it can do more than draw straight
// lines: each activation, with its slope, and then a line which bends.

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>

typedef tensor_t *(*activation_t)(tensor_pool_t *pool, tensor_t *a);

static void print_row(const char *name, const float *values, uint32_t n)
{
    printf("%-9s", name);
    for (uint32_t i = 0; i < n; i++)
    {
        // Without this, a tiny number below zero is -0.000
        printf("%8.3f", fabsf(values[i]) < 0.0005f ? 0 : values[i]);
    }
    printf("\n");
}

// Print what an activation makes of each number, and its slope there: how much the result
// changes when the number does
static bool print_activation(tensor_pool_t *pool, const char *name, activation_t activation, uint32_t n, const float *numbers)
{
    tensor_t *x = tensor_param(pool, tensor_vec(pool, n, numbers));
    tensor_t *y = activation(pool, x);
    if (!tensor_backward(tensor_sum(pool, y)))
    {
        fprintf(stderr, "backward failed\n");
        return false;
    }
    print_row(name, tensor_data(y), n);
    print_row("  slope", tensor_grad(x), n);
    return true;
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(64 * 1024);

    const float numbers[] = {-10, -2, -1, 0, 1, 2, 10};
    print_row("", numbers, 7);
    if (!print_activation(pool, "sigmoid", tensor_sigmoid, 7, numbers) || !print_activation(pool, "tanh", tensor_tanh, 7, numbers) ||
        !print_activation(pool, "relu", tensor_relu, 7, numbers) || !print_activation(pool, "gelu", tensor_gelu, 7, numbers) ||
        !print_activation(pool, "silu", tensor_silu, 7, numbers))
    {
        return EXIT_FAILURE;
    }

    // A plant which grows 0.5 cm each week, until it's moved into the sun in week 3. After
    // that it's 1.5 cm: the second part is 0 until then, and adds another 1 cm each week.
    tensor_t *week = tensor_mat(pool, 7, 1, (float[]){0, 1, 2, 3, 4, 5, 6});
    tensor_t *line = tensor_add(pool, tensor_mul(pool, week, tensor_vec(pool, 1, (float[]){0.5f})), tensor_vec(pool, 1, (float[]){2}));
    tensor_t *sun = tensor_relu(pool, tensor_add(pool, week, tensor_vec(pool, 1, (float[]){-3})));
    printf("\n");
    print_row("week", tensor_data(week), 7);
    print_row("line", tensor_data(line), 7);
    print_row("sun", tensor_data(sun), 7);
    print_row("height", tensor_data(tensor_add(pool, line, sun)), 7);

    tensor_pool_destroy(pool);
    return EXIT_SUCCESS;
}
