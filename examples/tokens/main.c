// Learn tokens from books with byte-pair encoding, and look at what they are.
// There's no network in this one.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>

#define TOKENS 4096
#define BOOKS_MAX (32 * 1024 * 1024) // Letters in all the books together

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

// Print text in quotes, so that the spaces can be seen
static void print_token(tensor_bpe_t *bpe, int32_t token)
{
    const char *text = tensor_bpe_token(bpe, token, NULL);
    printf("\"");
    for (; *text != 0; text++)
    {
        printf(*text == '\n' ? "\\n" : "%c", *text);
    }
    printf("\"");
}

// Print a sentence with | between its tokens
static bool print_pieces(tensor_pool_t *pool, tensor_bpe_t *bpe, const char *text)
{
    tensor_t *t = tensor_bpe_encode(pool, bpe, text, strlen(text));
    if (t == NULL)
    {
        return false;
    }
    printf("  ");
    for (uint32_t i = 0; i < tensor_nelems(t); i++)
    {
        printf("%s%s", i > 0 ? "|" : "", tensor_bpe_token(bpe, tensor_data_int32(t)[i], NULL));
    }
    printf("\n  %zu letters, %u tokens:", strlen(text), tensor_nelems(t));
    for (uint32_t i = 0; i < tensor_nelems(t); i++)
    {
        printf(" %d", tensor_data_int32(t)[i]);
    }
    printf("\n\n");
    return true;
}

// Read some books. The last tenth of each is kept back for testing, and the rest
// are joined together.
typedef struct
{
    char *train, *test;
    size_t ntrain, ntest;
} books_t;

static bool read_books(tensor_pool_t *pool, int n, char **paths, books_t *books)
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

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        fprintf(stderr, "usage: %s <text file> ...\n", argv[0]);
        return EXIT_FAILURE;
    }
    tensor_pool_t *pool = tensor_pool_create((size_t)4 * BOOKS_MAX);
    books_t books;
    if (pool == NULL || !read_books(pool, argc - 1, argv + 1, &books))
    {
        return EXIT_FAILURE;
    }
    tensor_bpe_t *bpe = tensor_bpe_train(pool, books.train, books.ntrain, TOKENS);
    if (bpe == NULL)
    {
        return EXIT_FAILURE;
    }
    printf("Learned %u tokens from %.1f million letters, in %d books\n", tensor_bpe_count(bpe), books.ntrain * 1e-6, argc - 1);

    printf("\nThe first pairs to be joined:\n");
    for (int32_t i = TENSOR_BPE_BYTES; i < TENSOR_BPE_BYTES + 12; i++)
    {
        int32_t a, b;
        if (!tensor_bpe_pair(bpe, i, &a, &b))
        {
            break;
        }
        printf("  %d  ", i);
        print_token(bpe, a);
        printf(" + ");
        print_token(bpe, b);
        printf(" = ");
        print_token(bpe, i);
        printf("\n");
    }
    printf("\nThe last ones:\n ");
    for (int32_t i = (int32_t)tensor_bpe_count(bpe) - 20; i < (int32_t)tensor_bpe_count(bpe); i++)
    {
        printf(" ");
        print_token(bpe, i);
        printf(i == (int32_t)tensor_bpe_count(bpe) - 11 ? "\n " : "");
    }

    printf("\n\nSentences, in tokens:\n\n");
    if (!print_pieces(pool, bpe, "It was the best of times, it was the worst of times") ||
        !print_pieces(pool, bpe, "Wherefore art thou Romeo?") ||
        !print_pieces(pool, bpe, "My smartphone needs charging."))
    {
        return EXIT_FAILURE;
    }

    // More tokens make the text shorter
    printf("The last tenth of each book, %.1f million letters, which it hasn't seen:\n", books.ntest * 1e-6);
    for (uint32_t count = 512; count <= TENSOR_BPE_MAX; count *= 2)
    {
        size_t used = tensor_pool_used(pool);
        tensor_bpe_t *other = tensor_bpe_train(pool, books.train, books.ntrain, count);
        tensor_t *t = tensor_bpe_encode(pool, other, books.test, books.ntest);
        if (t == NULL)
        {
            return EXIT_FAILURE;
        }
        printf("  %4u tokens to choose from: %6u needed, %.1f letters each\n", tensor_bpe_count(other), tensor_nelems(t), (double)books.ntest / tensor_nelems(t));
        fflush(stdout);
        char *back = tensor_bpe_decode(pool, other, tensor_data_int32(t), tensor_nelems(t));
        if (back == NULL || memcmp(back, books.test, books.ntest) != 0)
        {
            fprintf(stderr, "the text has changed\n");
            return EXIT_FAILURE;
        }
        tensor_pool_rewind(pool, used);
    }
    printf("\nEvery time, they turned back into exactly the same text\n");
    tensor_pool_destroy(pool);
    return EXIT_SUCCESS;
}
