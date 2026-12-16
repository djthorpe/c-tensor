#include <stdio.h>
#include <string.h>
#include "books.h"

// Read a whole file
static char *read_file(tensor_pool_t *pool, const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL)
    {
        perror(path);
        return NULL;
    }
    char *text = NULL;
    if (fseek(file, 0, SEEK_END) == 0 && ftell(file) > 0)
    {
        *size = (size_t)ftell(file);
        rewind(file);
        text = tensor_pool_alloc(pool, *size + 1, NULL);
    }
    if (text == NULL || fread(text, 1, *size, file) != *size)
    {
        fprintf(stderr, "%s: can't read it\n", path);
        text = NULL;
    }
    fclose(file);
    return text;
}

bool books_load(tensor_pool_t *pool, int n, char **paths, books_t *books)
{
    *books = (books_t){.train = tensor_pool_alloc(pool, BOOKS_MAX, NULL), .test = tensor_pool_alloc(pool, BOOKS_MAX, NULL)};
    if (books->train == NULL || books->test == NULL)
    {
        return false;
    }
    for (int i = 0; i < n; i++)
    {
        size_t used = tensor_pool_used(pool), size;
        char *text = read_file(pool, paths[i], &size);
        if (text == NULL)
        {
            return false;
        }
        // Split at the end of a line
        size_t split = size / 10 * 9;
        while (split < size && (split == 0 || text[split - 1] != '\n'))
        {
            split++;
        }
        // Or in the middle of one, if there's no later line to keep back
        if (split == size)
        {
            split = size - (size + 9) / 10;
        }
        if (split > BOOKS_MAX - books->ntrain || size - split > BOOKS_MAX - books->ntest)
        {
            fprintf(stderr, "the books are too long\n");
            return false;
        }
        memcpy(books->train + books->ntrain, text, split);
        memcpy(books->test + books->ntest, text + split, size - split);
        books->ntrain += split;
        books->ntest += size - split;
        tensor_pool_rewind(pool, used);
    }
    return true;
}
