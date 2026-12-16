// Learn tokens from books with byte-pair encoding, and look at what they are.
// There's no network in this one.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include "books.h"

#define TOKENS 4096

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

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        fprintf(stderr, "usage: %s <text file> ...\n", argv[0]);
        return EXIT_FAILURE;
    }
    tensor_pool_t *pool = tensor_pool_create((size_t)4 * BOOKS_MAX);
    books_t books;
    if (pool == NULL || !books_load(pool, argc - 1, argv + 1, &books))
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
