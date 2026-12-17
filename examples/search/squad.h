// Paragraphs from Wikipedia, with questions which people wrote about them, from the
// SQuAD dataset

#ifndef SQUAD_H
#define SQUAD_H

#include <stdbool.h>
#include <stdint.h>
#include <tensor/tensor.h>

#define ANSWERS 6 // Most answers kept for a question

typedef struct
{
    const char *text;
    uint32_t paragraph;           // The one it's about
    const char *answers[ANSWERS]; // Pieces of the paragraph. Different people chose different ones.
    uint32_t nanswers;
} question_t;

typedef struct
{
    const char *text;
    uint32_t first, n; // Its questions
} paragraph_t;

typedef struct
{
    paragraph_t *paragraphs;
    question_t *questions;
    uint32_t nparagraphs, nquestions;
} squad_t;

// Read the paragraphs which are short enough, with their questions. Returns false, after
// printing the reason, on error.
bool squad_load(tensor_pool_t *pool, const char *path, squad_t *squad);

// Whether one of the right answers is in what a network said, as whole words
bool squad_right(const char *said, const question_t *question);

#endif
