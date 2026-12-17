// Questions and answers which people wrote, from the databricks-dolly-15k dataset

#ifndef DOLLY_H
#define DOLLY_H

#include <stdbool.h>
#include <stddef.h>
#include <tensor/tensor.h>

typedef struct
{
    const char *question, *answer;
} dolly_t;

// A question with two things to tell apart, such as "Identify which car manufacturer is
// British or American: Buick, Bentley"
typedef struct
{
    char start[128];    // "Identify which car manufacturer is"
    char kinds[2][64];  // "British" and "American"
    char things[2][64]; // "Buick" and "Bentley"
    int right;          // Which kind the first thing is. The second is the other.
} choice_t;

typedef struct
{
    dolly_t *train, *test;
    choice_t *choices; // Also kept apart from training
    size_t ntrain, ntest, nchoices;
} dolly_list_t;

// Read the questions which need no other text to answer, with a short answer, and only
// ASCII characters. Some are kept apart for testing. Returns false, after printing the
// reason, on error.
bool dolly_load(tensor_pool_t *pool, const char *path, dolly_list_t *list);

#endif
