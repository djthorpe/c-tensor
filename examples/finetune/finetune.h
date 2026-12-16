// What all of the training here shares

#ifndef FINETUNE_H
#define FINETUNE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>

#define LENGTH 1024 // Tokens in each piece of text: as many as GPT-2 can read at once
#define BATCH 4     // Pieces in each step

// Some text as tokens, and whether to learn from each. The network reads the others
// too, but isn't marked on guessing them.
typedef struct
{
    int32_t *tokens;
    bool *learn;
    uint32_t size, max;
} text_t;

// Make an empty text with room for max tokens. Returns false if the pool is full.
bool text_create(tensor_pool_t *pool, text_t *text, uint32_t max);

// Turn some letters into tokens, and add them. Returns false, after printing the
// reason, if there isn't room.
bool text_add(text_t *text, tensor_bpe_t *bpe, const char *letters, size_t size, bool learn);

// Add the token which GPT-2 has seen at the end of each page. It knows that what
// comes next is about something else.
bool text_end(text_t *text, tensor_bpe_t *bpe);

// How well the network guesses a text, in bits for each letter. Networks with
// different tokens can be compared by this, as they couldn't by the loss for each
// token. Adds how many letters it read to letters. Returns NAN on error.
double text_test(tensor_pool_t *pool, nn_t *net, tensor_bpe_t *bpe, const text_t *text, double *letters);

typedef struct
{
    uint32_t steps; // In total
    float rate;     // The highest learning rate. It climbs to it, then falls.
    uint32_t done;  // Steps so far
    size_t peak;    // The most memory which a step needed
} training_t;

// Train the network on pieces from anywhere in a text, until this many steps are done.
// Returns the mean loss over those steps, or NAN on error.
double text_train(tensor_pool_t *pool, nn_t *net, tensor_math_rand_generator_t *rng, const text_t *text, training_t *training, uint32_t until);

#endif
