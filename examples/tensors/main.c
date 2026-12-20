// What a tensor is, and the simplest things to do with one: the sales of a fruit stall.
//
// Nothing is learned here. Each operation makes a new tensor from others.

#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>

int main(void)
{
    // Every tensor is in a pool of memory, which is freed all at once
    tensor_pool_t *pool = tensor_pool_create(64 * 1024);

    // Two rows, for two days, and three columns: apples, pears and plums
    tensor_t *morning = tensor_mat(pool, 2, 3, (float[]){5, 2, 8, 3, 4, 6});
    tensor_t *afternoon = tensor_mat(pool, 2, 3, (float[]){1, 0, 2, 2, 1, 0});
    tensor_t *returned = tensor_mat(pool, 2, 3, (float[]){0, 1, 0, 0, 0, 3});
    tensor_print("morning", morning);

    // One number at a time, with the one in the same place
    tensor_t *sold = tensor_add(pool, morning, afternoon);
    tensor_print("\nmorning + afternoon", sold);
    sold = tensor_sub(pool, sold, returned);
    tensor_print("\nless what was returned", sold);

    // A price for each fruit, which is used for both days
    tensor_t *price = tensor_vec(pool, 3, (float[]){3, 4, 1});
    tensor_t *money = tensor_mul(pool, sold, price);
    tensor_print("\nsold x price", money);

    // All of the numbers together
    tensor_print("\nsum", tensor_sum(pool, money));
    tensor_print("\nmean", tensor_mean(pool, money));

    // The same numbers, seen in another way: only the second day, and then in three rows
    tensor_print("\nthe second day", tensor_slice(pool, sold, 1, 1));
    tensor_print("\nreshaped", tensor_reshape(pool, sold, (uint32_t[]){3, 2, 0}));

    // How much the total changes with each price. As a parameter, the price has a gradient,
    // which tensor_backward works out.
    price = tensor_param(pool, price);
    tensor_t *total = tensor_sum(pool, tensor_mul(pool, sold, price));
    if (!tensor_backward(total))
    {
        fprintf(stderr, "backward failed\n");
        return EXIT_FAILURE;
    }
    tensor_print("\nprice", price);

    tensor_pool_destroy(pool);
    return EXIT_SUCCESS;
}
