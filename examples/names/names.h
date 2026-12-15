#ifndef NAMES_H
#define NAMES_H

#include <tensor/tensor.h>

#define NAMES_MAX 15     // Longest name
#define NAMES_CHARS 27   // 0 marks the start or end of a name, and 1-26 are a-z
#define NAMES_EDGE 0

// A list of names, in lower case
typedef struct
{
    char (*names)[NAMES_MAX + 1];
    uint32_t count;
} names_t;

/**
 * Load the names, one per line. Every tenth is kept back for testing.
 *
 * @param pool        The pool to load into
 * @param path        The file of names
 * @param train       Set to the names to train with
 * @param test        Set to the names to test with
 * @return            false, after printing the reason, on error
 */
bool names_load(tensor_pool_t *pool, const char *path, names_t *train, names_t *test);

/**
 * Return true if a name is in the list
 */
bool names_contain(const names_t *list, const char *name);

/**
 * Convert between a letter and its number, 1-26
 */
int32_t names_number(char letter);
char names_letter(int32_t number);

/**
 * Return the loss from ignoring what came before, and predicting each
 * character by how often it's found in the training names. A network should do
 * better than this.
 */
float names_baseline(const names_t *train, const names_t *test);

#endif
