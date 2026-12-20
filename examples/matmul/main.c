// Multiplying matrices, which is most of the work in a network: what a fruit stall earns
// each day, with its own prices and with those of the stall next door.

#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(64 * 1024);

    // What was sold: a row for each day, and a column for each fruit
    tensor_t *sold = tensor_mat(pool, 2, 3, (float[]){6, 1, 10, 5, 5, 3});
    tensor_print("sold", sold);

    // The prices: a row for each fruit, and a column for each stall
    tensor_t *prices = tensor_mat(pool, 3, 2, (float[]){3, 2, 4, 5, 1, 2});
    tensor_print("\nprices", prices);

    // Each day with each stall's prices: a row of one, and a column of the other
    tensor_t *money = tensor_matmul(pool, sold, prices);
    tensor_print("\nsold x prices", money);

    // The rent for each stall is the same every day
    tensor_t *rent = tensor_vec(pool, 2, (float[]){-5, -8});
    tensor_print("\nafter the rent", tensor_add(pool, money, rent));

    // Rows as columns, and columns as rows
    tensor_t *turned = tensor_transpose(pool, prices, 0, 1);
    tensor_print("\nprices, transposed", turned);

    // With a row for each stall, tensor_matmul_t gives the same answer
    tensor_print("\nsold x prices, again", tensor_matmul_t(pool, sold, turned));

    // How much the total changes with each price. As a parameter, they have a gradient,
    // which tensor_backward works out.
    prices = tensor_param(pool, prices);
    if (!tensor_backward(tensor_sum(pool, tensor_matmul(pool, sold, prices))))
    {
        fprintf(stderr, "backward failed\n");
        return EXIT_FAILURE;
    }
    tensor_print("\nprices", prices);

    tensor_pool_destroy(pool);
    return EXIT_SUCCESS;
}
