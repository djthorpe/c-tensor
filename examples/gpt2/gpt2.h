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

// The same without the last layer, which turns each row of numbers into a score for every
// token. So the result is those rows: [batch, n, 768].
nn_t *gpt2_load_rows(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, tensor_bpe_t **bpe);

// The same as gpt2_load with packed weights, to take less memory: TENSOR_FLOAT16, TENSOR_Q8 or
// TENSOR_Q4. The first time, this makes a packed copy next to the file, and one of the
// tokenizer. After that it only reads those, unless the file has been replaced.
nn_t *gpt2_load_packed(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const char *path, tensor_dtype_t dtype, tensor_bpe_t **bpe);

#endif
