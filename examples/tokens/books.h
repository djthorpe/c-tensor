// Loads books from text files, for the examples which learn from them.

#ifndef BOOKS_H
#define BOOKS_H

#include <stdbool.h>
#include <stddef.h>
#include <tensor/tensor.h>

#define BOOKS_MAX (32 * 1024 * 1024) // Letters in all the books together

typedef struct
{
    char *train, *test;
    size_t ntrain, ntest; // Letters in each
} books_t;

// Read some books. The last tenth of each is kept back for testing, and the rest
// are joined together. Needs room for 3 * BOOKS_MAX in the pool. Returns false,
// after printing the reason, on error.
bool books_load(tensor_pool_t *pool, int n, char **paths, books_t *books);

#endif
