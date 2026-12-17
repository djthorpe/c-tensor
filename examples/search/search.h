// Two ways to find the paragraph which answers a question

#ifndef SEARCH_H
#define SEARCH_H

#include <stdbool.h>
#include <stdint.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "squad.h"

///////////////////////////////////////////////////////////////////////////////
// BY WORDS

typedef struct
{
    char word[32]; // In small letters
    uint32_t paragraph;
} entry_t;

// Like the index at the back of a book: every word, in order, with where it is
typedef struct
{
    entry_t *entries;
    uint32_t n, nparagraphs;
    uint32_t *lengths; // Words in each paragraph
    double mean;       // Words in a typical one
} index_t;

bool index_create(tensor_pool_t *pool, const squad_t *squad, index_t *index);

// Give each paragraph a score, which is higher the more words of the question are in it,
// above all rare ones. This is BM25.
void index_search(const index_t *index, const char *question, float *scores);

// How many of the question's words are in few paragraphs, and how many of those are in
// this one
void index_shared(const index_t *index, const char *question, uint32_t paragraph, uint32_t *rare, uint32_t *shared);

///////////////////////////////////////////////////////////////////////////////
// BY MEANING

#define TEXTS 32 // Most to turn into rows at once

// Turn some texts into a row of numbers each: [n, width]. Each row has a mean of 0 and a
// variance of 1, so multiplying two of them and adding up the results says how alike they
// are. net is from gpt2_load_rows.
tensor_t *meaning_create(tensor_pool_t *pool, nn_t *net, tensor_bpe_t *bpe, const char **texts, uint32_t n, bool training);

// How alike each of a and b are, from -1 to 1: [rows of a, rows of b]
tensor_t *meaning_compare(tensor_pool_t *pool, tensor_t *a, tensor_t *b);

// The rows for many texts, kept in another pool. step is zeroed for each few of them.
// Returns NULL, after printing the reason, on error.
tensor_t *meaning_create_all(tensor_pool_t *pool, tensor_pool_t *step, nn_t *net, tensor_bpe_t *bpe, const char **texts, uint32_t n);

///////////////////////////////////////////////////////////////////////////////
// BOTH

// Everything needed to search
typedef struct
{
    const squad_t *squad;
    index_t index;
    tensor_t *paragraphs; // A row for each
    tensor_t *questions;  // The same, for those in the dataset. NULL until search_questions.
    float *scores[3];     // For each way
} search_t;

typedef enum
{
    BY_WORDS,
    BY_MEANING,
    BY_BOTH,
} way_t;

// Read every paragraph. step is zeroed.
bool search_create(tensor_pool_t *pool, tensor_pool_t *step, nn_t *net, tensor_bpe_t *bpe, const squad_t *squad, search_t *search);

// Read every question in the dataset too, to measure with. step is zeroed.
bool search_questions(tensor_pool_t *pool, tensor_pool_t *step, nn_t *net, tensor_bpe_t *bpe, search_t *search);

// Score every paragraph in all three ways, for a question and its row
bool search_run(search_t *search, const char *question, const float *row);

// The paragraph with the highest score in one of them
uint32_t search_best(const search_t *search, way_t way);

// How often it finds the right paragraph, for every question in the dataset
typedef struct
{
    uint32_t n, first[3], five[3]; // It's the best one, or one of the best five
} found_t;

// Adds up all of the questions in found[0], and then splits them by how many of their
// rare words are in the right paragraph: none, up to a third, up to two thirds, or more
#define SPLITS 5
bool search_test(search_t *search, found_t found[SPLITS]);

#endif
