#ifndef TENSOR_GGUF_H
#define TENSOR_GGUF_H

#include <stdbool.h>
#include <stdint.h>
#include "tensor.h"

///////////////////////////////////////////////////////////////////////////////
// GGUF FILES
//
// GGUF is the file format llama.cpp uses for models. A file holds metadata
// (named values, such as "general.name") and named tensors. To write one,
// create it, add to it, then call tensor_gguf_write. To load one, call
// tensor_gguf_read, then ask for what you need by name.
//
// Every type of tensor here is supported: float32, int32, float16, Q8_0 and
// Q4_0. A file with any other, such as Q4_K, is rejected when it's read. Metadata
// can be a list of strings, but other arrays are skipped, and so is a list if any
// of its strings has a zero in the middle.
//
// The format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

// Opaque file contents
typedef struct tensor_gguf_instance tensor_gguf_t;

/**
 * Create empty file contents
 */
tensor_gguf_t *tensor_gguf_create(tensor_pool_t *pool);

/**
 * Add metadata. By convention, keys are lower case words separated by dots.
 *
 * @return            false if the key is already used, or the pool is full
 */
bool tensor_gguf_set_string(tensor_gguf_t *gguf, const char *key, const char *value);
bool tensor_gguf_set_uint32(tensor_gguf_t *gguf, const char *key, uint32_t value);
bool tensor_gguf_set_float32(tensor_gguf_t *gguf, const char *key, float value);
bool tensor_gguf_set_strings(tensor_gguf_t *gguf, const char *key, const char *const *values, uint32_t count);

/**
 * Add a tensor. Its values aren't copied, so it must last until the file is
 * written.
 *
 * @param name        Up to 63 characters
 * @return            false if the name is already used or too long, or the pool
 *                    is full
 */
bool tensor_gguf_add(tensor_gguf_t *gguf, const char *name, tensor_t *t);

/**
 * Write everything added to a file, replacing it if it exists. If writing
 * fails, the existing file is left as it was.
 *
 * @return            false, after printing the reason, on error
 */
bool tensor_gguf_write(tensor_gguf_t *gguf, const char *path);

/**
 * Read a file. Every size in it is checked, so a damaged file is rejected
 * rather than causing a crash.
 *
 * @param pool        The pool for the contents, including all the tensors
 * @return            The contents, or NULL, after printing the reason, on error
 */
tensor_gguf_t *tensor_gguf_read(tensor_pool_t *pool, const char *path);

/**
 * Get metadata by key
 *
 * tensor_gguf_get_uint32 accepts any integer type which fits.
 * tensor_gguf_get_strings sets count to how many there are.
 *
 * @return            NULL or false if there's no such key, or it's another type
 */
const char *tensor_gguf_get_string(tensor_gguf_t *gguf, const char *key);
bool tensor_gguf_get_uint32(tensor_gguf_t *gguf, const char *key, uint32_t *value);
bool tensor_gguf_get_float32(tensor_gguf_t *gguf, const char *key, float *value);
const char *const *tensor_gguf_get_strings(tensor_gguf_t *gguf, const char *key, uint32_t *count);

/**
 * Get a tensor by name, or NULL if there isn't one
 */
tensor_t *tensor_gguf_get(tensor_gguf_t *gguf, const char *name);

/**
 * Print the metadata, and the name, type and shape of each tensor
 */
void tensor_gguf_print(tensor_gguf_t *gguf);

#endif
