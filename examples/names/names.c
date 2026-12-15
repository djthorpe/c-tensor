#include <stdio.h>
#include <string.h>
#include <math.h>
#include "names.h"

#define TEST_EVERY 10

int32_t names_number(char letter)
{
    return letter - 'a' + 1;
}

char names_letter(int32_t number)
{
    return (char)('a' + number - 1);
}

// Read the next name. Returns 1 for a name, 0 at the end and -1 on error.
static int names_next(FILE *f, char name[NAMES_MAX + 1])
{
    char line[NAMES_MAX + 3]; // Room for the newline, to tell if it's too long
    if (fgets(line, sizeof(line), f) == NULL)
    {
        return ferror(f) ? -1 : 0;
    }
    size_t len = strcspn(line, "\r\n");
    line[len] = 0;
    if (len == 0 || len > NAMES_MAX || strspn(line, "abcdefghijklmnopqrstuvwxyz") != len)
    {
        return -1;
    }
    strcpy(name, line);
    return 1;
}

bool names_load(tensor_pool_t *pool, const char *path, names_t *train, names_t *test)
{
    FILE *f = fopen(path, "r");
    if (f == NULL)
    {
        fprintf(stderr, "%s: can't open\n", path);
        return false;
    }

    // Count the names, then go back and load them
    char name[NAMES_MAX + 1];
    uint32_t count = 0;
    int next;
    while ((next = names_next(f, name)) == 1)
    {
        count++;
    }
    if (next < 0 || count < TEST_EVERY)
    {
        fprintf(stderr, "%s: line %u isn't a name, or there are too few\n", path, count + 1);
        fclose(f);
        return false;
    }
    train->count = test->count = 0;
    train->names = tensor_pool_alloc(pool, count * sizeof(name), NULL);
    test->names = tensor_pool_alloc(pool, count * sizeof(name), NULL);
    bool ok = train->names != NULL && test->names != NULL;
    if (ok && fseek(f, 0, SEEK_SET) != 0)
    {
        fprintf(stderr, "%s: can't go back to the start\n", path);
        ok = false;
    }
    for (uint32_t i = 0; ok && i < count; i++)
    {
        if (names_next(f, name) != 1)
        {
            fprintf(stderr, "%s: can't read line %u again\n", path, i + 1);
            ok = false;
            break;
        }
        names_t *list = i % TEST_EVERY == TEST_EVERY - 1 ? test : train;
        strcpy(list->names[list->count++], name);
    }
    fclose(f);
    return ok;
}

bool names_contain(const names_t *list, const char *name)
{
    for (uint32_t i = 0; i < list->count; i++)
    {
        if (strcmp(list->names[i], name) == 0)
        {
            return true;
        }
    }
    return false;
}

// Count each character, including the end of each name
static uint32_t names_frequencies(const names_t *list, uint32_t counts[NAMES_CHARS])
{
    uint32_t total = 0;
    memset(counts, 0, NAMES_CHARS * sizeof(counts[0]));
    for (uint32_t i = 0; i < list->count; i++)
    {
        for (const char *c = list->names[i]; *c != 0; c++)
        {
            counts[names_number(*c)]++;
            total++;
        }
        counts[NAMES_EDGE]++;
        total++;
    }
    return total;
}

float names_baseline(const names_t *train, const names_t *test)
{
    uint32_t seen[NAMES_CHARS], wanted[NAMES_CHARS];
    uint32_t nseen = names_frequencies(train, seen);
    uint32_t nwanted = names_frequencies(test, wanted);
    float loss = 0;
    for (int i = 0; i < NAMES_CHARS; i++)
    {
        if (wanted[i] > 0)
        {
            loss -= wanted[i] * logf((float)seen[i] / nseen);
        }
    }
    return loss / nwanted;
}
