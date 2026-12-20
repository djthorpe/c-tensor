// Bringing numbers to a sensible size: each row by itself, whatever scale it was measured in,
// and then in a network with many layers.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>

#define DAYS 5
#define LAYERS 20
#define WIDTH 16
#define EPSILON 1e-5f

typedef enum
{
    NOTHING,
    LAYERNORM,
    RMSNORM
} norm_t;

// Print a tensor, with a name for each row
static void print_rows(const char *const *names, tensor_t *t, int digits)
{
    uint32_t cols = tensor_dim(t, 1);
    for (uint32_t i = 0; i < tensor_dim(t, 0); i++)
    {
        printf("%-12s", names[i]);
        for (uint32_t j = 0; j < cols; j++)
        {
            // Without this, a tiny number below zero is -0.000
            float x = tensor_data(t)[i * cols + j];
            printf("%8.*f", digits, fabsf(x) < 0.0005f ? 0 : x);
        }
        printf("\n");
    }
}

// The typical size of the numbers: the square root of the mean of their squares
static float size_of(tensor_pool_t *pool, tensor_t *t)
{
    return sqrtf(tensor_item(tensor_mean(pool, tensor_mul(pool, t, t))));
}

// Send some numbers through many layers, and print their size on the way. Each layer has random
// weights of its own, which are the same every time apart from their size.
static void print_layers(tensor_pool_t *pool, const char *name, float weights, norm_t norm)
{
    tensor_pool_zero(pool);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    tensor_t *x = tensor_randn(pool, rng, (uint32_t[]){1, WIDTH, 0}, 1);
    printf("%-18s", name);
    for (uint32_t i = 0; i <= LAYERS; i++)
    {
        if (i == 0 || i == 1 || i == 5 || i == 10 || i == LAYERS)
        {
            float size = size_of(pool, x);
            printf("%11.*f", size < 0.01f ? 6 : 2, size);
        }
        x = tensor_matmul(pool, x, tensor_randn(pool, rng, (uint32_t[]){WIDTH, WIDTH, 0}, weights));
        if (norm == LAYERNORM)
        {
            x = tensor_layernorm(pool, x);
        }
        else if (norm == RMSNORM)
        {
            x = tensor_rmsnorm(pool, x, EPSILON);
        }
    }
    printf("\n");
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(256 * 1024);

    // The same five days, on two scales
    const char *const scales[] = {"celsius", "fahrenheit"};
    tensor_t *weather = tensor_mat(pool, 2, DAYS, (float[]){10, 15, 20, 25, 30, 50, 59, 68, 77, 86});
    printf("temperatures\n");
    print_rows(scales, weather, 0);
    printf("\nlayernorm\n");
    print_rows(scales, tensor_layernorm(pool, weather), 3);
    printf("\nrmsnorm\n");
    print_rows(scales, tensor_rmsnorm(pool, weather, EPSILON), 3);

    // Five runs, where 0 is the same on both scales
    const char *const units[] = {"miles", "kilometres"};
    tensor_t *runs = tensor_mat(pool, 2, DAYS, (float[]){5, 10, 5, 15, 10, 8.05f, 16.09f, 8.05f, 24.14f, 16.09f});
    printf("\nruns\n");
    print_rows(units, runs, 2);
    printf("\nrmsnorm\n");
    print_rows(units, tensor_rmsnorm(pool, runs, EPSILON), 3);

    // The size of the numbers in a network with many layers
    printf("\n%-18s%11u%11u%11u%11u%11u\n", "after layer", 0, 1, 5, 10, LAYERS);
    print_layers(pool, "weights of 0.4", 0.4f, NOTHING);
    print_layers(pool, "weights of 0.15", 0.15f, NOTHING);
    print_layers(pool, "0.4, layernorm", 0.4f, LAYERNORM);
    print_layers(pool, "0.15, layernorm", 0.15f, LAYERNORM);
    print_layers(pool, "0.4, rmsnorm", 0.4f, RMSNORM);
    print_layers(pool, "0.15, rmsnorm", 0.15f, RMSNORM);

    tensor_pool_destroy(pool);
    return EXIT_SUCCESS;
}
