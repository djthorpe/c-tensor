// Asking a network which was trained to have conversations

#ifndef CHAT_H
#define CHAT_H

#include "../instruct/instruct.h"

// The same as instruct_answer, for SmolLM2. The question is written as part of a
// conversation, in the form it was trained on:
//
//     <|im_start|>system
//     You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
//     <|im_start|>user
//     What is the capital of France?<|im_end|>
//     <|im_start|>assistant
//
// The answer is whatever it writes next, up to another <|im_end|>.
const char *chat_answer(const asked_t *asked, const char *question, uint32_t max, bool *ended);

#endif
