#ifndef TENSOR_BPE_H
#define TENSOR_BPE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "gguf.h"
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
//
// GPT-2's tokenizer is the same kind, and can be loaded from a GGUF file. It has
// 50,257 tokens, its own order for the single bytes, its own rules for splitting
// text into words, and a token for the end of a text.
//
// So can SmolLM2's, which is like GPT-2's, except that each digit is a token by itself.
// It also has tokens with a meaning of their own, such as "<|im_start|>", which marks
// where somebody starts to speak. They're called special here.

// Tokens which are single bytes
#define TENSOR_BPE_BYTES 256

// Most tokens which tensor_bpe_train can make. A file can have more.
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
 * @return            false if it isn't made from two, or there's no such token
 */
bool tensor_bpe_pair(tensor_bpe_t *bpe, int32_t token, int32_t *a, int32_t *b);

/**
 * Return the token which marks the end of a text, or -1 if there isn't one, as in
 * a tokenizer from tensor_bpe_train. tensor_bpe_encode never makes it, even if its
 * name, "<|endoftext|>", is in the text.
 */
int32_t tensor_bpe_end(tensor_bpe_t *bpe);

/**
 * Return the special token with this name, such as "<|im_start|>", or -1 if there isn't
 * one. The end of a text is one of them. tensor_bpe_encode never makes them, so that
 * nobody can put one in a text by writing its name: add them between the parts.
 */
int32_t tensor_bpe_special(tensor_bpe_t *bpe, const char *name);

/**
 * Whether a token is special
 */
bool tensor_bpe_is_special(tensor_bpe_t *bpe, int32_t token);

/**
 * Turn text into tokens
 *
 * SmolLM2 has no tokens for a few bytes which are rare, or never found in UTF-8. Those
 * are left out.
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
 * int32 tensor named "pairs". Those from elsewhere also have the order of their single
 * bytes, their rules for splitting words, and their special tokens.
 *
 * @return            false, after printing the reason, on error
 */
bool tensor_bpe_save(tensor_bpe_t *bpe, const char *path);

/**
 * Get the tokenizer from a GGUF file which has been read: one saved by
 * tensor_bpe_save, or a GPT-2 or SmolLM2 network in the form used by llama.cpp
 *
 * @param pool        The pool for the tokenizer. The file isn't needed afterwards.
 * @return            The tokenizer, or NULL, after printing the reason, on error
 */
tensor_bpe_t *tensor_bpe_from_gguf(tensor_pool_t *pool, tensor_gguf_t *file);

/**
 * Read a GGUF file, and get the tokenizer from it. Everything in the file is read
 * into the pool, so if a network is in there too, tensor_gguf_read and
 * tensor_bpe_from_gguf save reading it twice.
 *
 * @return            The tokenizer, or NULL, after printing the reason, on error
 */
tensor_bpe_t *tensor_bpe_load(tensor_pool_t *pool, const char *path);

#endif
