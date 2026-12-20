// Telling positions apart by turning: each row of numbers is turned by an angle which depends
// on its position, so that the score of two rows depends on how far apart they are.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>

#define WORDS 6
#define SIZE 4 // The numbers for each word, which are two pairs
#define BASE 100

static void print_rows(tensor_t *t, uint32_t first)
{
    uint32_t cols = tensor_dim(t, 1);
    for (uint32_t i = 0; i < tensor_dim(t, 0); i++)
    {
        printf("%8u", first + i);
        for (uint32_t j = 0; j < cols; j++)
        {
            // Without this, a tiny number below zero is -0.000
            float x = tensor_data(t)[i * cols + j];
            printf("%8.3f", fabsf(x) < 0.0005f ? 0 : x);
        }
        printf("\n");
    }
}

// The same word in every position, as a query and as a key. Print the score of each query
// with each key, with the first word at this position.
static void print_scores(tensor_pool_t *pool, tensor_t *words, uint32_t first)
{
    tensor_t *turns = tensor_turns(pool, first, WORDS, SIZE, BASE);
    tensor_t *turned = tensor_rotate(pool, words, turns);
    printf("%8s", "");
    for (uint32_t i = 0; i < WORDS; i++)
    {
        printf("%8u", first + i);
    }
    printf("\n");
    print_rows(tensor_matmul_t(pool, turned, turned), first);
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(64 * 1024);

    // Each word is two points, both at 1, 0
    tensor_t *words = tensor_add(pool, tensor_mat(pool, WORDS, SIZE, NULL), tensor_vec(pool, SIZE, (float[]){1, 0, 1, 0}));

    // Without positions, every score is the same
    printf("scores, with no positions\n");
    print_rows(tensor_matmul_t(pool, words, words), 0);

    // Turn each by its position: the first point quickly, and the second slowly
    printf("\nturned\n");
    print_rows(tensor_rotate(pool, words, tensor_turns(pool, 0, WORDS, SIZE, BASE)), 0);

    printf("\nscores, after turning\n");
    print_scores(pool, words, 0);

    // The same words, further on in the text
    printf("\nscores, 100 positions later\n");
    print_scores(pool, words, 100);

    tensor_pool_destroy(pool);
    return EXIT_SUCCESS;
}
