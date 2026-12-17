#ifndef TENSOR_GRAMMAR_H
#define TENSOR_GRAMMAR_H

#include <stdbool.h>
#include <stdint.h>
#include "bpe.h"
#include "tensor.h"

///////////////////////////////////////////////////////////////////////////////
// GRAMMARS
//
// Rules for what a network may write. They don't change the network: at each step,
// any token which would break the rules can't be picked.
//
// The rules are in the form which llama.cpp uses, called GBNF. Each has a name, and
// the text has to fit the one called root:
//
//     root   ::= "The answer is " (number | "unknown") "."
//     number ::= "-"? [0-9]+
//
//     "text"        exactly this
//     [a-z_]        one of these characters, which have to be ASCII
//     [^"\n]        any character but these
//     .             any character
//     name          whatever fits the rule with this name
//     a b           a, and then b
//     a | b         either of them
//     (a b)         a group
//     a? a* a+      at most one, any number, or at least one
//     a{3} a{1,3}   three, or from one to three. a{2,} is at least two.
//     # words       a comment, up to the end of the line
//
// In "" and [], \n \r \t \\ \" \[ \] \- \^ and \x41 can be used. \xE9 is the character é.
// A rule ends with its line, except inside ( ), or after ::= or a |. So a rule for nothing
// at all is a ::= "".

// Opaque grammar
typedef struct tensor_grammar_instance tensor_grammar_t;

/**
 * Read some rules
 *
 * @param pool        The pool for the grammar. It needs about 12 MB with GPT-2's
 *                    tokens.
 * @param bpe         The tokenizer, which must last as long as the grammar
 * @param end         The token which ends a text, as for nn_generate. It's only
 *                    allowed where the text fits the rules. nn_generate needs one,
 *                    or it fails once the text is complete and nothing else fits.
 *                    -1 is for reading tokens with tensor_grammar_accept.
 * @param rules       The rules. They aren't needed afterwards.
 * @return            The grammar, or NULL, after printing the reason, on error. One
 *                    is a rule which can start with itself, as "a ::= a | b" does, or
 *                    which never ends, as "a ::= b a" does.
 */
tensor_grammar_t *tensor_grammar_create(tensor_pool_t *pool, tensor_bpe_t *bpe, int32_t end, const char *rules);

/**
 * Go back to the start of the rules, for another text
 */
void tensor_grammar_start(tensor_grammar_t *grammar);

/**
 * Return whether a token can come next
 */
bool tensor_grammar_allows(tensor_grammar_t *grammar, int32_t token);

/**
 * Add a token to the text
 *
 * @return            false if it can't come next. The grammar is as it was.
 */
bool tensor_grammar_accept(tensor_grammar_t *grammar, int32_t token);

/**
 * Return whether the text so far fits the rules, so that it can end here
 */
bool tensor_grammar_can_end(tensor_grammar_t *grammar);

/**
 * Add the grammar to a way of picking tokens, for nn_generate or tensor_pick. It
 * starts the grammar again, so call it once for each text:
 *
 *     tensor_pick_t pick = tensor_grammar_pick(grammar, (tensor_pick_t){0});
 *     n = nn_generate(pool, net, memory, tokens, n, max, end, &pick);
 *
 * The rules are only for the new tokens, and not for those it starts from. A text
 * which is cut off at max may not be complete: see tensor_grammar_can_end.
 *
 * It replaces allowed, picked and data in pick, and keeps the rest. To rule out other
 * tokens too, write an allowed which also calls tensor_grammar_allows.
 */
tensor_pick_t tensor_grammar_pick(tensor_grammar_t *grammar, tensor_pick_t pick);

#endif
