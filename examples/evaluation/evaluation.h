// The same questions for two networks, and the same way to mark the answers

#ifndef EVALUATION_H
#define EVALUATION_H

#include <stdbool.h>
#include <tensor/tensor.h>
#include "../finetune/facts.h"
#include "../instruct/instruct.h"
#include "../search/squad.h"

typedef struct
{
    const char *name;
    asked_t asked;
    const char *(*answer)(const asked_t *asked, const char *question, uint32_t max, bool *ended);
    const char *before; // What comes before the first word of an answer
} model_t;

#define MODELS 2

// Ask a question. With rules, which are a grammar with a rule called answer, the answer has
// to fit them. work is for the grammar, and is zeroed first. The answer lasts until the
// next question. Returns NULL on error.
const char *model_ask(model_t *model, tensor_pool_t *work, const char *question, const char *rules, uint32_t max, bool *ended);

// Ask both of them everything, and print how many answers are right. With print set, the
// answers are printed too. Returns false on error.
bool evaluation_test(model_t models[MODELS], tensor_pool_t *work, const countries_t *countries, const squad_t *squad, bool print);

#endif
