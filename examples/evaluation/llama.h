// Loading networks which are built like Llama, as most of the open ones since GPT-2 are

#ifndef LLAMA_H
#define LLAMA_H

#include <tensor/bpe.h>
#include <tensor/nn.h>

// Load a network from a GGUF file in the form used by llama.cpp, with its tokenizer.
// length is the most tokens it should be able to read at once, as many of them can read
// far more than is needed here. The weights are float32 afterwards. If gradients are off
// for the pool, it can't be trained, but takes half of the memory.
//
// Returns the network, or NULL, after printing the reason, on error.
nn_t *llama_load(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, uint32_t length, tensor_bpe_t **bpe);

#endif
