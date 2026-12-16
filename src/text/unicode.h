#ifndef TEXT_UNICODE_H
#define TEXT_UNICODE_H

#include <stddef.h>
#include <stdint.h>

// What kind of character it is, in any language
typedef enum
{
    UNICODE_LETTER,
    UNICODE_NUMBER,
    UNICODE_SPACE,
    UNICODE_OTHER,
} unicode_kind_t;

// Read the character at the start of some UTF-8 text, and return how many bytes
// it takes, from 1 to 4. The size of the text must be at least 1. If the bytes
// aren't UTF-8, the first is taken by itself, as UNICODE_OTHER.
uint32_t unicode_next(const char *text, size_t size, unicode_kind_t *kind);

#endif
