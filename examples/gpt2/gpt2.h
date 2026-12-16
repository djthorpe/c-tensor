#ifndef GPT2_H
#define GPT2_H

#include <tensor/bpe.h>
#include <tensor/nn.h>

// Load GPT-2 from a GGUF file in the form used by llama.cpp, with its tokenizer.
// The weights can be any type in the file, and are float32 afterwards. If gradients
// are off for the pool, it can't be trained, but takes half of the memory.
//
// Returns the network, or NULL, after printing the reason, on error.
nn_t *gpt2_load(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, tensor_bpe_t **bpe);

#endif
