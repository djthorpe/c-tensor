// Have a conversation with the GPT trained on books. It's kept as a script, like
// the plays the network has read, and the two sides take turns to add to it.

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../books_gpt/books_gpt.h"

#define TURNS_MAX 1000   // Most turns in a conversation
#define LINE_SIZE 512    // Most letters in one turn
#define REPLY 48         // Most tokens in a reply
#define TEMPERATURE 0.7f // Below 1 is more careful

typedef struct
{
    const char *name;
    char text[LINE_SIZE];
} turn_t;

// Write the script from one of the turns onwards, finishing with the name of
// whoever speaks next. This is the prompt: everything the network will know.
// Returns its tokens, or NULL on error.
static tensor_t *write_script(tensor_pool_t *pool, tensor_bpe_t *bpe, const turn_t *turns, int first, int nturns, const char *next, char **script)
{
    size_t size = strlen(next) + 3;
    for (int i = first; i < nturns; i++)
    {
        size += strlen(turns[i].name) + strlen(turns[i].text) + 4;
    }
    *script = tensor_pool_alloc(pool, size, NULL);
    if (*script == NULL)
    {
        return NULL;
    }
    size_t used = 0;
    for (int i = first; i < nturns; i++)
    {
        used += (size_t)snprintf(*script + used, size - used, "%s.\n%s\n\n", turns[i].name, turns[i].text);
    }
    snprintf(*script + used, size - used, "%s.\n", next);
    return tensor_bpe_encode(pool, bpe, *script, strlen(*script));
}

// Let the network carry on from the script, one token at a time, until it has
// finished this speech. A blank line ends it: if we didn't stop there, the
// network would go on to write the other side's next line too.
static bool reply(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_bpe_t *bpe, tensor_t *script, char text[LINE_SIZE])
{
    int32_t tokens[LENGTH + 1];
    uint32_t n = tensor_nelems(script), size = 0;
    memcpy(tokens, tensor_data_int32(script), n * sizeof(int32_t));
    text[0] = 0;
    for (int i = 0; i < REPLY; i++)
    {
        if (nn_generate(pool, net, memory, tokens, n, n + 1, -1, &(tensor_pick_t){.temperature = TEMPERATURE}) != n + 1)
        {
            return false;
        }
        uint32_t length;
        const char *piece = tensor_bpe_token(bpe, tokens[n], &length);
        if (piece == NULL)
        {
            fprintf(stderr, "the network and the tokenizer don't belong together\n");
            return false;
        }
        if (size == 0 && strspn(piece, " \n") == length)
        {
            continue; // Nothing said yet, so pick again
        }
        n++;
        if (size + length >= LINE_SIZE)
        {
            break;
        }
        memcpy(text + size, piece, length + 1);
        size += length;
        char *end = strstr(text, "\n\n");
        if (end != NULL)
        {
            *end = 0;
            break;
        }
    }
    return true;
}

// Names are in capitals in the plays
static void capitals(char *name)
{
    for (; *name != 0; name++)
    {
        *name = (char)toupper((unsigned char)*name);
    }
}

int main(int argc, char **argv)
{
    if (argc != 5)
    {
        fprintf(stderr, "usage: %s <saved network> <saved tokenizer> <your name> <the network's name>\n", argv[0]);
        return EXIT_FAILURE;
    }
    char *you = argv[3], *them = argv[4];
    capitals(you);
    capitals(them);
    tensor_pool_t *params = tensor_pool_create((size_t)256 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)512 * 1024 * 1024);
    turn_t *turns = malloc(TURNS_MAX * sizeof(turn_t));
    if (params == NULL || step == NULL || turns == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);
    nn_t *net = nn_load(params, rng, argv[1]);
    tensor_bpe_t *bpe = tensor_bpe_load(params, argv[2]);
    nn_memory_t *memory = nn_memory_create(params, net);
    if (net == NULL || bpe == NULL || memory == NULL)
    {
        return EXIT_FAILURE;
    }
    printf("You are %s, and the network is %s. Press return on an empty line to stop.\n", you, them);

    int first = 0, nturns = 0; // The network has forgotten the turns before first
    char *script = NULL;
    while (nturns + 2 <= TURNS_MAX)
    {
        // Your turn
        turn_t *turn = &turns[nturns];
        printf("\n%s: ", you);
        fflush(stdout);
        if (fgets(turn->text, LINE_SIZE, stdin) == NULL || turn->text[strspn(turn->text, " \t\r\n")] == 0)
        {
            break;
        }
        if (strchr(turn->text, '\n') == NULL && !feof(stdin))
        {
            // Ignore the rest of the line, or it would be taken for the next turn
            for (int c = getchar(); c != '\n' && c != EOF;)
            {
                c = getchar();
            }
            printf("(that's too long)\n");
            continue;
        }
        turn->text[strcspn(turn->text, "\r\n")] = 0;
        turn->name = you;

        // Write out the script again. If there's no room left for a reply,
        // forget the oldest turns.
        int from = first;
        tensor_t *tokens;
        for (;; from++)
        {
            tensor_pool_zero(step);
            tokens = write_script(step, bpe, turns, from, nturns + 1, them, &script);
            if (tokens == NULL)
            {
                return EXIT_FAILURE;
            }
            if (tensor_nelems(tokens) + REPLY <= LENGTH + 1 || from == nturns)
            {
                break;
            }
        }
        if (tensor_nelems(tokens) + REPLY > LENGTH + 1)
        {
            printf("(that's too long for the network to read)\n");
            continue;
        }
        first = from;
        nturns++;

        // The network's turn
        turn = &turns[nturns++];
        turn->name = them;
        if (!reply(step, net, memory, bpe, tokens, turn->text))
        {
            fprintf(stderr, "writing failed\n");
            return EXIT_FAILURE;
        }
        printf("%s: %s\n", them, turn->text);
        printf("  (read %u tokens", tensor_nelems(tokens));
        if (first > 0)
        {
            printf(", and has forgotten the first %d turn%s", first, first == 1 ? "" : "s");
        }
        printf(")\n");
    }
    if (nturns > 0)
    {
        // Everything up to the network's last reply. Write it out again, as the
        // latest script may have been one which was too long.
        tensor_pool_zero(step);
        if (write_script(step, bpe, turns, first, nturns - 1, them, &script) == NULL)
        {
            return EXIT_FAILURE;
        }
        printf("\n\nThe last prompt, which is all that the network knew:\n\n%s\n", script);
    }
    free(turns);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
