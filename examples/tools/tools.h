// Two tools which a network can ask for, and teaching it to

#ifndef TOOLS_H
#define TOOLS_H

#include <stdbool.h>
#include <stdint.h>
#include <tensor/bpe.h>
#include <tensor/grammar.h>
#include <tensor/math.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../finetune/facts.h"
#include "../instruct/dolly.h"
#include "../instruct/instruct.h"

///////////////////////////////////////////////////////////////////////////////
// TOOLS

#define CALL 128  // Room for a call
#define RESULT 64 // Room for a result

// Run what the network asks for, and write the result. These are the calls:
//
//     calculator: 23 * 17
//     capital: France
//     people: France
//
// The result is "unknown" if there's no answer. Returns false if the call can't be read.
bool tool_run(const countries_t *countries, const char *call, char result[RESULT]);

// Rules for what the network writes: a call which tool_run can read, or no call at all
extern const char *const tools_rules;

///////////////////////////////////////////////////////////////////////////////
// EXAMPLES

typedef enum
{
    KIND_CAPITAL,
    KIND_PEOPLE,
    KIND_SUM,
    KIND_UNKNOWN, // About a place which isn't in the list
    KIND_STORY,   // A sum which isn't written as one
    KIND_NONE,    // No tool is needed
    KINDS,
} kind_t;

typedef struct
{
    kind_t kind;
    char question[256];
    char call[CALL]; // Empty if none is needed
    char result[RESULT];
    char answer[512];
} example_t;

// Make up a question, with the right call and answer. With test set, it's about a country
// which is kept apart, and asked in other words. digits is how long the numbers in a sum
// are, or 0 for any length up to 4. ways is how many wordings of each question to choose
// from, or 0 for all of them.
void example_create(tensor_math_rand_generator_t *rng, const countries_t *countries, kind_t kind, bool test, int digits, size_t ways, example_t *example);

///////////////////////////////////////////////////////////////////////////////
// TRAINING

typedef struct
{
    int32_t tokens[ROW], next[ROW]; // next has what to learn after each token
} lesson_t;

// Turn an example into tokens. Returns false if it's too long.
bool lesson_create(tensor_pool_t *work, tensor_bpe_t *bpe, const example_t *example, lesson_t *lesson);

// The mean loss for some of them
tensor_t *lessons_loss(tensor_pool_t *pool, nn_t *net, lesson_t *const *lessons, uint32_t n);

///////////////////////////////////////////////////////////////////////////////
// ASKING

#define MAX_CALLS 3 // For one question

typedef struct
{
    asked_t asked;
    const countries_t *countries;
    tensor_grammar_t *grammar; // For the calls, or NULL
} tools_t;

// What happened with a question
typedef struct
{
    int calls;             // How many there were
    char call[CALL];       // The first one
    char result[RESULT];   // ... and its result
    bool unread;           // Whether one couldn't be read
    char answer[512];      // What it said in the end
} reply_t;

// Answer a question, and run any calls. Returns false on error.
bool tools_answer(const tools_t *tools, const char *question, reply_t *reply);

// Whether this is the last number in a text. The ones before it may only repeat the
// question, as in "3 * 1 is 4."
bool tools_last_number(const char *text, const char *want);

#endif
