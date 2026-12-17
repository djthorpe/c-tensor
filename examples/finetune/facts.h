// Facts to teach GPT-2, and questions to find out what it knows

#ifndef FACTS_H
#define FACTS_H

#include <stdbool.h>
#include <stdint.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "finetune.h"

#define COUNTRIES 256 // Room for this many

typedef struct
{
    char name[64], capital[64];
    char continent[3]; // AF, AS, EU, NA, SA or OC
    double people;
    bool taught; // Or kept back, to find out what it says when it wasn't
    bool known;  // Whether GPT-2 knew the capital before any training
} country_t;

typedef struct
{
    country_t all[COUNTRIES];
    int n;
} countries_t;

// How to ask about a capital
typedef enum
{
    ASK_SENTENCE, // "The capital of France is the city of". No sentence like it is taught.
    ASK_TOLD,     // The same, after being told the answer in another sentence
    ASK_QUESTION, // "Question: What is the capital of France?", then "Answer:"
} ask_t;

// What it answered, counted over several countries
typedef struct
{
    int right, wrong, unsure;
} answers_t;

// Read the countries from GeoNames' countryInfo.txt. Every fourth isn't taught.
// Returns false, after printing the reason, on error.
bool countries_load(const char *path, countries_t *countries);

// Whether a text starts with the capital of a country, as a whole word: "Romeo" doesn't
// start with Rome
bool country_starts(const char *text, const country_t *country);

// Ask for the capital of one country, taking the likeliest token each time. Sets mark to
// 1 if it's right, 0 if it's wrong, or -1 if it says that it doesn't know. Returns false,
// after printing the reason, if the network couldn't be asked.
bool country_ask(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe, const country_t *country, ask_t how, int *mark);

// Ask about all the countries which were taught, or all those which weren't. Returns false
// if the network couldn't be asked.
bool countries_ask(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe, const countries_t *countries, ask_t how, bool taught, answers_t *answers);

// Add every country which is taught to a text, in a random order, each fact in several
// ways
bool countries_teach(text_t *text, tensor_bpe_t *bpe, tensor_math_rand_generator_t *rng, const countries_t *countries);

// Add a question about each of them, with its answer. If honest is set, the answer is
// that it doesn't know, for any country which it didn't know before.
bool countries_question(text_t *text, tensor_bpe_t *bpe, tensor_math_rand_generator_t *rng, const countries_t *countries, bool honest);

// Add an article from Wikipedia to a text
bool article_teach(text_t *text, tensor_bpe_t *bpe, const char *path);

// Ask about what's in the articles, and print the answers. Returns how many are right, or
// -1 if the network couldn't be asked.
#define ARTICLE_QUESTIONS 10
int articles_ask(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe);

#endif
