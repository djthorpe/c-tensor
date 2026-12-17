#include <stdio.h>
#include <string.h>
#include "chat.h"

#define MAX_TOKENS 640 // Longest conversation, with the answer

typedef struct
{
    const asked_t *asked;
    int32_t tokens[MAX_TOKENS];
    uint32_t n;
    bool ok;
} chat_t;

static void add_text(chat_t *chat, const char *text)
{
    tensor_t *t = tensor_bpe_encode(chat->asked->pool, chat->asked->bpe, text, strlen(text));
    chat->ok = chat->ok && t != NULL && chat->n + tensor_nelems(t) < MAX_TOKENS;
    if (chat->ok)
    {
        memcpy(chat->tokens + chat->n, tensor_data_int32(t), tensor_nelems(t) * sizeof(int32_t));
        chat->n += tensor_nelems(t);
    }
}

// Add <|im_start|> or <|im_end|>. Each is a single token, which never comes from a text.
// So a question can't pretend to be the end of itself, and the start of something else.
static void add_special(chat_t *chat, const char *name)
{
    const int32_t token = tensor_bpe_special(chat->asked->bpe, name);
    chat->ok = chat->ok && token >= 0 && chat->n + 1 < MAX_TOKENS;
    if (chat->ok)
    {
        chat->tokens[chat->n++] = token;
    }
}

static void add_turn(chat_t *chat, const char *who, const char *text)
{
    add_special(chat, "<|im_start|>");
    add_text(chat, who);
    add_text(chat, text);
    add_special(chat, "<|im_end|>");
    add_text(chat, "\n");
}

const char *chat_answer(const asked_t *asked, const char *question, uint32_t max, bool *ended)
{
    tensor_pool_zero(asked->pool);
    const char *read = asked->read ? asked->read : "";
    const size_t size = strlen(read) + strlen(question) + 3;
    char *text = tensor_pool_alloc(asked->pool, size, NULL);
    if (text == NULL)
    {
        return NULL;
    }
    snprintf(text, size, "%s%s%s", read, read[0] ? "\n\n" : "", question);

    chat_t chat = {.asked = asked, .ok = true};
    add_turn(&chat, "system\n", "You are a helpful AI assistant named SmolLM, trained by Hugging Face");
    add_turn(&chat, "user\n", text);
    add_special(&chat, "<|im_start|>");
    add_text(&chat, "assistant\n");
    if (!chat.ok || chat.n + max > MAX_TOKENS)
    {
        fprintf(stderr, "the question is too long\n");
        return NULL;
    }
    const uint32_t total = nn_generate(asked->pool, asked->net, asked->memory, chat.tokens, chat.n, chat.n + max, tensor_bpe_end(asked->bpe), asked->pick);
    if (total == 0)
    {
        return NULL;
    }
    *ended = total < chat.n + max;
    return total > chat.n ? tensor_bpe_decode(asked->pool, asked->bpe, chat.tokens + chat.n, total - chat.n) : "";
}
