// Training on questions with answers, and finding out what that changed

#ifndef INSTRUCT_H
#define INSTRUCT_H

#include <stdbool.h>
#include <stdint.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../finetune/facts.h"
#include "dolly.h"

#define ROW 128 // Most tokens in a question with its answer
#define ROWS 16 // Questions in each step

///////////////////////////////////////////////////////////////////////////////
// TRAINING

// Questions with their answers as tokens, each in a row of its own. They're all written
// as "Question: ...", and then "Answer: ..." on the next line.
typedef struct
{
    int32_t (*tokens)[ROW + 1];
    uint32_t (*range)[2]; // Where the answer starts, and where it ends
    uint32_t n;
} rows_t;

// Leaves out those which are too long. Returns false, after printing the reason, on
// error.
bool rows_create(tensor_pool_t *pool, tensor_bpe_t *bpe, const dolly_t *questions, size_t n, rows_t *rows);

// The mean loss for the answers in rows order[0] to order[n - 1]. The questions aren't
// part of it.
tensor_t *rows_loss(tensor_pool_t *pool, nn_t *net, const rows_t *rows, const uint32_t *order, uint32_t n, bool training);

///////////////////////////////////////////////////////////////////////////////
// ASKING

// Everything needed to ask a network something
typedef struct
{
    tensor_pool_t *pool; // Zeroed for each question
    nn_t *net;
    nn_memory_t *memory;
    tensor_bpe_t *bpe;
    const tensor_pick_t *pick; // NULL for the likeliest
    const char *read;          // Some text to put in front of the question, or NULL
} asked_t;

// Answer a question, and stop after max tokens. Sets ended if it stopped by
// itself. The answer is in the pool. Returns NULL on error.
const char *instruct_answer(const asked_t *asked, const char *question, uint32_t max, bool *ended);

// Whether an answer has the capital of a country in it, as a word of its own. The name of
// the country doesn't count: Tunis is the start of Tunisia.
bool instruct_has_capital(const char *answer, const country_t *country);

// Whether an answer about a country names a continent, such as Africa. "African" counts
// too, but not the name of the country: South Africa may be said to be in Asia.
bool instruct_has_continent(const char *answer, const country_t *country, const char *continent);

// What a network does with the questions which were kept apart
typedef struct
{
    double bits;             // For each letter of the answers which people wrote
    int asked, ended;        // Questions, and how often its answer came to an end
    int choices, right[2];   // With two things to tell apart, in each order
    int countries, capitals; // How many, and how many capitals it gets right
} instruct_test_t;

// Returns false, after printing the reason, on error
bool instruct_test(const asked_t *asked, const dolly_list_t *list, const countries_t *countries, instruct_test_t *result);

#endif
