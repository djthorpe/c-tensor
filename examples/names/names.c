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

void names_shuffle(names_t *list, tensor_math_rand_generator_t *rng)
{
    for (uint32_t i = list->count; i > 1; i--)
    {
        uint32_t j = (uint32_t)(tensor_math_rand_uint64(rng) % i);
        char name[NAMES_MAX + 1];
        memcpy(name, list->names[i - 1], sizeof(name));
        memmove(list->names[i - 1], list->names[j], sizeof(name));
        memcpy(list->names[j], name, sizeof(name));
    }
}

bool names_batch(tensor_pool_t *pool, const names_t *list, uint32_t start, uint32_t n, tensor_t **x, tensor_t **y)
{
    uint32_t longest = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        uint32_t len = (uint32_t)strlen(list->names[start + i]);
        longest = len > longest ? len : longest;
    }
    *x = tensor_create_int32(pool, (uint32_t[]){longest + 1, n, 0}, NULL);
    *y = tensor_create_int32(pool, (uint32_t[]){longest + 1, n, 0}, NULL);
    if (*x == NULL || *y == NULL)
    {
        return false;
    }
    int32_t *px = tensor_data_int32(*x), *py = tensor_data_int32(*y);
    for (uint32_t i = 0; i < n; i++)
    {
        const char *name = list->names[start + i];
        uint32_t len = (uint32_t)strlen(name);
        for (uint32_t t = 0; t <= longest; t++)
        {
            px[t * n + i] = t > 0 && t <= len ? names_number(name[t - 1]) : NAMES_EDGE;
            py[t * n + i] = t < len ? names_number(name[t]) : t == len ? NAMES_EDGE : TENSOR_IGNORE;
        }
    }
    return true;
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
