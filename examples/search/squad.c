#define _GNU_SOURCE // For strcasestr
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include "squad.h"

#define LONGEST 650 // Bytes in the longest paragraph, so that it's less than 192 tokens
#define MAX_PARAGRAPHS 20000
#define MAX_QUESTIONS 100000

///////////////////////////////////////////////////////////////////////////////
// READING JSON

static uint32_t hex(const char *at)
{
    char digits[5] = {0};
    memcpy(digits, at, strnlen(at, 4));
    return (uint32_t)strtoul(digits, NULL, 16);
}

// Write a character as UTF-8
static char *utf8(char *out, uint32_t c)
{
    if (c < 0x80)
    {
        *out++ = (char)c;
        return out;
    }
    const int more = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
    *out++ = (char)((0xFF00u >> (more + 1) & 0xFFu) | c >> (6 * more));
    for (int i = more - 1; i >= 0; i--)
    {
        *out++ = (char)(0x80 | (c >> (6 * i) & 0x3F));
    }
    return out;
}

// Read the text which starts after the quote at from, and write it over itself, as it
// can only get shorter. Spaces and new lines in a row become one space. Returns where
// the text ends in the file, or NULL if it doesn't.
static char *json_text(char *from, char **text)
{
    char *at = from + 1, *out = at;
    *text = out;
    for (; *at != '"'; at++)
    {
        uint32_t c = (unsigned char)*at;
        bool raw = c >= 0x80; // One byte of a character which is already UTF-8
        if (c == 0)
        {
            return NULL;
        }
        if (c == '\\')
        {
            c = (unsigned char)*++at;
            if (c == 0)
            {
                return NULL;
            }
            if (c == 'u')
            {
                c = hex(at + 1);
                at += strnlen(at + 1, 4);

                // Characters above 0xFFFF are written as two halves
                if (c >= 0xD800 && c < 0xDC00 && at[1] == '\\' && at[2] == 'u')
                {
                    c = 0x10000 + ((c - 0xD800) << 10) + ((hex(at + 3) - 0xDC00) & 0x3FF);
                    at += 2 + strnlen(at + 3, 4);
                }
            }
            else if (strchr("ntrbf", (int)c) != NULL)
            {
                c = ' ';
            }
        }
        if (c == ' ' || c == '\n' || c == '\t' || (c == 0xA0 && !raw))
        {
            if (out > *text && out[-1] != ' ')
            {
                *out++ = ' ';
            }
            continue;
        }
        if (raw)
        {
            *out++ = (char)c;
            continue;
        }
        out = utf8(out, c);
    }
    if (out > *text && out[-1] == ' ')
    {
        out--;
    }

    // The quote at the end is still needed if the text reaches it, and is past anything
    // written
    *out = 0;
    return at;
}

///////////////////////////////////////////////////////////////////////////////
// THE LIST

// The whole file, with a zero after it
static char *read_file(tensor_pool_t *pool, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL)
    {
        fprintf(stderr, "can't open %s\n", path);
        return NULL;
    }
    long size = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    char *file = size > 0 ? tensor_pool_alloc(pool, (size_t)size + 1, NULL) : NULL;
    rewind(f);
    bool ok = file != NULL && fread(file, 1, (size_t)size, f) == (size_t)size;
    fclose(f);
    if (!ok)
    {
        fprintf(stderr, "can't read %s\n", path);
        return NULL;
    }
    file[size] = 0;
    return file;
}

// The file is a list of articles, each with paragraphs like this one:
//
//     {"context": "...", "qas": [{"answers": [{"text": "..."}], "question": "..."}]}
//
// Nothing else has these names, so the names are all it takes to tell what each text is.
bool squad_load(tensor_pool_t *pool, const char *path, squad_t *squad)
{
    *squad = (squad_t){0};
    squad->paragraphs = tensor_pool_alloc(pool, MAX_PARAGRAPHS * sizeof(paragraph_t), NULL);
    squad->questions = tensor_pool_alloc(pool, MAX_QUESTIONS * sizeof(question_t), NULL);
    char *at = squad->paragraphs && squad->questions ? read_file(pool, path) : NULL;
    if (at == NULL)
    {
        return false;
    }
    const char *name = "";
    question_t next = {0};
    bool keep = false;
    while ((at = strchr(at, '"')) != NULL)
    {
        char *text;
        at = json_text(at, &text);
        if (at == NULL)
        {
            break;
        }
        at++;
        if (*at == ':')
        {
            name = text;
            continue;
        }
        if (strcmp(name, "context") == 0)
        {
            keep = strlen(text) <= LONGEST && squad->nparagraphs < MAX_PARAGRAPHS;
            if (keep)
            {
                squad->paragraphs[squad->nparagraphs++] = (paragraph_t){text, squad->nquestions, 0};
            }
            next = (question_t){0};
        }
        else if (strcmp(name, "text") == 0 && next.nanswers < ANSWERS)
        {
            next.answers[next.nanswers++] = text;
        }
        else if (strcmp(name, "question") == 0)
        {
            if (keep && squad->nquestions < MAX_QUESTIONS)
            {
                next.text = text;
                next.paragraph = squad->nparagraphs - 1;
                squad->questions[squad->nquestions++] = next;
                squad->paragraphs[next.paragraph].n++;
            }
            next = (question_t){0};
        }
    }
    if (squad->nquestions == 0)
    {
        fprintf(stderr, "%s: there are no questions in it\n", path);
        return false;
    }
    return true;
}

bool squad_right(const char *said, const question_t *q)
{
    for (uint32_t i = 0; i < q->nanswers; i++)
    {
        const size_t size = strlen(q->answers[i]);
        for (const char *at = said; size > 0 && (at = strcasestr(at, q->answers[i])) != NULL; at++)
        {
            if ((at == said || !isalnum((unsigned char)at[-1])) && !isalnum((unsigned char)at[size]))
            {
                return true;
            }
        }
    }
    return false;
}
