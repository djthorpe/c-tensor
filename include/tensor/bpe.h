#ifndef TENSOR_BPE_H
#define TENSOR_BPE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "tensor.h"

///////////////////////////////////////////////////////////////////////////////
// TOKENS
//
// Turns text into numbers for a network to read, and back again. Each number
// stands for a token: a letter, a word, or a piece of one.
//
// Which tokens there are is learned from some text, with byte-pair encoding
// (BPE). The first 256 are the single bytes, so any text can be encoded. Then
// the two tokens found next to each other most often are joined to make a new
// one, again and again, until there are enough.
//
// The text is split into words first, and a token never crosses from one to the
// next. The space before a word is part of it, so " the" is one token, and
// putting tokens back together needs no rules about spaces.

// Tokens which are single bytes
#define TENSOR_BPE_BYTES 256

// Most tokens which tensor_bpe_train can make
#define TENSOR_BPE_MAX 8192

// Opaque tokenizer
typedef struct tensor_bpe_instance tensor_bpe_t;

/**
 * Learn tokens from some text
 *
 * @param pool        The pool for the tokenizer
 * @param text        The text. It isn't needed afterwards.
 * @param size        The number of bytes in the text
 * @param count       How many tokens to have: more than TENSOR_BPE_BYTES, and
 *                    at most TENSOR_BPE_MAX. There are fewer if it runs out of
 *                    pairs which are found more than once.
 * @return            The tokenizer, or NULL, after printing the reason, on error
 */
tensor_bpe_t *tensor_bpe_train(tensor_pool_t *pool, const char *text, size_t size, uint32_t count);

/**
 * Return how many tokens there are
 */
uint32_t tensor_bpe_count(tensor_bpe_t *bpe);

/**
 * Return the text of a token, which ends with a zero, or NULL if there's no such
 * token. Sets size, unless it's NULL, to the number of bytes without the zero.
 */
const char *tensor_bpe_token(tensor_bpe_t *bpe, int32_t token, uint32_t *size);

/**
 * Get the two tokens which were joined to make this one
 *
 * @return            false if it's a single byte, or there's no such token
 */
bool tensor_bpe_pair(tensor_bpe_t *bpe, int32_t token, int32_t *a, int32_t *b);

/**
 * Turn text into tokens
 *
 * @param pool        The pool for the result
 * @param bpe         The tokenizer
 * @param text        The text
 * @param size        The number of bytes in the text, at least one
 * @return            int32 [n], or NULL, after printing the reason, on error
 */
tensor_t *tensor_bpe_encode(tensor_pool_t *pool, tensor_bpe_t *bpe, const char *text, size_t size);

/**
 * Turn tokens back into text
 *
 * @param pool        The pool for the result
 * @param bpe         The tokenizer
 * @param tokens      The tokens
 * @param n           How many there are
 * @return            The text, which ends with a zero, or NULL, after printing
 *                    the reason, on error
 */
char *tensor_bpe_decode(tensor_pool_t *pool, tensor_bpe_t *bpe, const int32_t *tokens, size_t n);

/**
 * Save a tokenizer to a GGUF file: the pairs which were joined, in order, as an
 * int32 tensor named "pairs". Everything else follows from those.
 *
 * @return            false, after printing the reason, on error
 */
bool tensor_bpe_save(tensor_bpe_t *bpe, const char *path);

/**
 * Load a tokenizer saved by tensor_bpe_save
 *
 * @return            The tokenizer, or NULL, after printing the reason, on error
 */
tensor_bpe_t *tensor_bpe_load(tensor_pool_t *pool, const char *path);

#endif
