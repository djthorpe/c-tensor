// Questions with a better and a worse answer, and learning from them

#ifndef PAIRS_H
#define PAIRS_H

#include <stdbool.h>
#include <stdint.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../instruct/instruct.h"

#define UNSURE "not something I know"
#define PAIR 64 // Most tokens in a question with its answer

typedef struct
{
    int32_t tokens[2][PAIR + 1]; // With the better answer, then with the worse one
    uint32_t range[2][2];        // Where each answer starts, and where it ends
    float before;                // How much likelier the better one was before training
} pair_t;

// What to learn from each pair: the mean loss is
//
//     prefer * tensor_prefer(better, worse) - direct * log(chance of better)
typedef struct
{
    float prefer, beta; // That the better answer is better: beta is for tensor_prefer
    float direct;       // To give the better answer
} learn_t;

// Ask for a capital, and put the answer in said. Sets mark to 1 if it's right, 0 if it's
// wrong, or -1 if it says that it doesn't know. Returns false, after printing the reason,
// if the network couldn't be asked.
bool pair_ask(const asked_t *asked, const country_t *country, char said[256], int *mark);

// Make a pair from a network's own answer and "not something I know". Its own is the
// better one if it's right. Returns false, after printing the reason, on error.
bool pair_create(const asked_t *asked, const country_t *country, const char *own, bool right, pair_t *pair);

// The mean loss for some pairs, for training. Returns NULL on error.
tensor_t *pairs_loss(tensor_pool_t *pool, nn_t *net, pair_t *const *pairs, uint32_t n, const learn_t *learn);

#endif
