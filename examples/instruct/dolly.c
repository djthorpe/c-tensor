#include <stdio.h>
#include <string.h>
#include <strings.h>
#include "dolly.h"

#define LINE (64 * 1024) // Longest line in the file
#define MAX_ANSWER 300   // Letters in the longest answer
#define MAX_QUESTIONS 16384
#define TEST_EVERY 10    // Keep one in this many apart
#define CHOICE_EVERY 4   // The same for those with two things to tell apart

///////////////////////////////////////////////////////////////////////////////
// READING JSON

// Each line of the file is one question, as
//
//     {"instruction": "...", "context": "...", "response": "...", "category": "..."}
//
// Find the text with this name, and put it in out, which has as much room as the line.
// Returns false if it isn't there, or has characters which aren't ASCII.
static bool json_text(const char *line, const char *name, char *out)
{
    char key[32];
    snprintf(key, sizeof(key), "\"%s\": \"", name);
    const char *at = strstr(line, key);
    if (at == NULL)
    {
        return false;
    }
    for (at += strlen(key); *at != '"'; at++)
    {
        if (*at == 0 || (unsigned char)*at > 127)
        {
            return false;
        }
        if (*at != '\\')
        {
            *out++ = *at;
            continue;
        }

        // In this file, \u is only used for what isn't ASCII
        at++;
        switch (*at)
        {
        case 'n':
            *out++ = '\n';
            break;
        case 't':
            *out++ = '\t';
            break;
        case '"':
        case '\\':
        case '/':
            *out++ = *at;
            break;
        default:
            return false;
        }
    }
    *out = 0;
    return true;
}

// Take the spaces and new lines off both ends
static char *trim(char *text)
{
    while (*text != 0 && strchr(" \n\t", *text) != NULL)
    {
        text++;
    }
    size_t n = strlen(text);
    while (n > 0 && strchr(" \n\t", text[n - 1]) != NULL)
    {
        text[--n] = 0;
    }
    return text;
}

static const char *keep(tensor_pool_t *pool, const char *text)
{
    size_t size = strlen(text) + 1;
    char *copy = tensor_pool_alloc(pool, size, NULL);
    return copy ? memcpy(copy, text, size) : NULL;
}

///////////////////////////////////////////////////////////////////////////////
// TWO THINGS TO TELL APART

// Copy from one place to another, without spaces at either end. Returns false if
// there's nothing there, or not enough room.
static bool part(const char *from, const char *to, char *out, size_t size)
{
    while (from < to && *from == ' ')
    {
        from++;
    }
    while (to > from && strchr(" ?.", to[-1]) != NULL)
    {
        to--;
    }
    size_t n = (size_t)(to - from);
    if (n == 0 || n >= size)
    {
        return false;
    }
    memcpy(out, from, n);
    out[n] = 0;
    return true;
}

// Which kind the answer says that something is, or -1 if it doesn't
static int kind_of(const choice_t *c, const char *thing, const char *answer)
{
    const char *at = strstr(answer, thing);
    if (at == NULL || strncmp(at + strlen(thing), " is ", 4) != 0)
    {
        return -1;
    }
    at += strlen(thing) + 4;
    for (int i = 0; i < 2; i++)
    {
        if (strncasecmp(at, c->kinds[i], strlen(c->kinds[i])) == 0)
        {
            return i;
        }
    }
    return -1;
}

static bool choice_read(const char *question, const char *answer, choice_t *c)
{
    const char *is = strstr(question, " is "), *colon = strchr(question, ':');
    const char *or = is ? strstr(is, " or ") : NULL, *comma = colon ? strchr(colon, ',') : NULL;
    if (strncmp(question, "Identify which ", 15) != 0 || or == NULL || comma == NULL || or > colon || strchr(comma + 1, ',') != NULL)
    {
        return false;
    }
    const char *end = question + strlen(question);
    if (!part(question, is + 3, c->start, sizeof(c->start)) || !part(is + 4, or, c->kinds[0], sizeof(c->kinds[0])) || !part(or + 4, colon, c->kinds[1], sizeof(c->kinds[1])) ||
        !part(colon + 1, comma, c->things[0], sizeof(c->things[0])) || !part(comma + 1, end, c->things[1], sizeof(c->things[1])))
    {
        return false;
    }
    c->right = kind_of(c, c->things[0], answer);
    return c->right >= 0 && kind_of(c, c->things[1], answer) == 1 - c->right;
}

///////////////////////////////////////////////////////////////////////////////
// THE LIST

bool dolly_load(tensor_pool_t *pool, const char *path, dolly_list_t *list)
{
    static char line[LINE], question[LINE], answer[LINE], context[LINE];
    *list = (dolly_list_t){0};
    list->train = tensor_pool_alloc(pool, MAX_QUESTIONS * sizeof(dolly_t), NULL);
    list->test = tensor_pool_alloc(pool, MAX_QUESTIONS * sizeof(dolly_t), NULL);
    list->choices = tensor_pool_alloc(pool, MAX_QUESTIONS * sizeof(choice_t), NULL);
    if (list->train == NULL || list->test == NULL || list->choices == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return false;
    }
    FILE *f = fopen(path, "r");
    if (f == NULL)
    {
        fprintf(stderr, "can't open %s\n", path);
        return false;
    }
    bool ok = true;
    size_t n = 0, nchoices = 0;
    while (ok && list->ntrain < MAX_QUESTIONS && fgets(line, sizeof(line), f) != NULL)
    {
        if (!json_text(line, "instruction", question) || !json_text(line, "context", context) || !json_text(line, "response", answer))
        {
            continue;
        }
        dolly_t d = {trim(question), trim(answer)};
        if (trim(context)[0] != 0 || d.question[0] == 0 || d.answer[0] == 0 || strlen(d.answer) > MAX_ANSWER)
        {
            continue;
        }
        choice_t c;
        if (choice_read(d.question, d.answer, &c))
        {
            if (nchoices++ % CHOICE_EVERY == 0)
            {
                list->choices[list->nchoices++] = c;
                continue;
            }

            // In most of these, the first thing is the second kind. So that it can't learn
            // that instead, there's another with the things the other way round.
            snprintf(context, sizeof(context), "%s %s or %s: %s, %s", c.start, c.kinds[0], c.kinds[1], c.things[1], c.things[0]);
            dolly_t other = {keep(pool, context), keep(pool, d.answer)};
            if (other.question == NULL || other.answer == NULL || list->ntrain == MAX_QUESTIONS - 1)
            {
                ok = false;
                continue;
            }
            list->train[list->ntrain++] = other;
        }
        d = (dolly_t){keep(pool, d.question), keep(pool, d.answer)};
        ok = d.question != NULL && d.answer != NULL;
        if (n++ % TEST_EVERY == 0)
        {
            list->test[list->ntest++] = d;
        }
        else
        {
            list->train[list->ntrain++] = d;
        }
    }
    fclose(f);
    if (!ok || list->ntrain == 0 || list->nchoices == 0)
    {
        fprintf(stderr, "%s: %s\n", path, ok ? "there are too few questions in it" : "out of memory");
        return false;
    }
    return true;
}
