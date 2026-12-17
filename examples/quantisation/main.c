// Store the GPT trained on books in fewer bits: first one block of its weights by
// hand, then the whole network, to see how small it gets, how much worse it is at
// reading, and what it writes.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../books_gpt/books_gpt.h"
#include "../tokens/books.h"

#define BATCH 16    // Pieces of text to read at once
#define BATCHES 20  // How many times, without a GPU. With one, it reads everything.
#define PROMPT "It was a dark night, and"
#define TEMPERATURE 0.8f
#define TIMES 10    // Write this many texts, to time it
#define SHOW 60     // Tokens of the first to print

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// Pack a block of weights into 4 bits, the long way round
static bool show_block(tensor_pool_t *pool, const float *weights)
{
    // Whichever is furthest from zero will be stored as -8
    float furthest = 0;
    for (int i = 0; i < TENSOR_BLOCK; i++)
    {
        furthest = fabsf(weights[i]) > fabsf(furthest) ? weights[i] : furthest;
    }
    float scale = furthest / -8;
    printf("One block of 32 weights. The furthest from zero is %.4f, so the scale is %.4f / -8 = %.5f\n\n", furthest, furthest, scale);
    printf("    weight   / scale   rounded   x scale     error\n");

    // The library should agree. It stores the scale as a float16, so not exactly.
    tensor_t *packed = tensor_pack(pool, tensor_vec(pool, TENSOR_BLOCK, weights), TENSOR_Q4);
    tensor_t *unpacked = tensor_unpack(pool, packed);
    bool ok = unpacked != NULL;
    for (int i = 0; ok && i < TENSOR_BLOCK; i++)
    {
        float integer = fminf(floorf(weights[i] / scale + 0.5f), 7); // The nearest, up to 7
        float value = integer == 0 ? 0 : integer * scale; // Not -0
        if (i < 8)
        {
            printf("  %8.4f  %8.2f  %8.0f  %8.4f  %8.4f\n", weights[i], weights[i] / scale, integer, value, value - weights[i]);
        }
        ok = fabsf(value - tensor_data(unpacked)[i]) < 0.001f * fabsf(furthest);
    }
    if (ok)
    {
        printf("  ... and 24 more\n\n  %d bytes as float32, and %zu packed\n", TENSOR_BLOCK * 4, tensor_bytes(packed));
    }
    return ok;
}

// The mean loss for guessing the next token, over the start of a text. Sets the
// time for each batch, in seconds.
static float test(tensor_pool_t *pool, nn_t *net, const int32_t *text, uint32_t batches, double *time)
{
    double total = 0, start = now();
    for (uint32_t i = 0; i < batches; i++, text += BATCH * LENGTH)
    {
        tensor_pool_zero(pool);
        tensor_t *x = tensor_create_int32(pool, (uint32_t[]){BATCH, LENGTH, 0}, text);
        tensor_t *y = tensor_create_int32(pool, (uint32_t[]){BATCH * LENGTH, 0}, text + 1);
        tensor_t *logits = x && y ? nn_forward(pool, net, x) : NULL;
        tensor_t *loss = logits ? tensor_cross_entropy(pool, tensor_reshape(pool, logits, (uint32_t[]){BATCH * LENGTH, tensor_dim(logits, 2), 0}), y) : NULL;
        if (!tensor_run(loss))
        {
            return NAN;
        }
        total += tensor_item(loss);
    }
    *time = (now() - start) / batches;
    return (float)(total / batches);
}

// Write some texts. Returns the time for each token in seconds, or zero on error,
// and sets tokens to the first text.
static double write_texts(tensor_pool_t *pool, nn_t *net, nn_memory_t *memory, tensor_t *prompt, int32_t tokens[LENGTH + 1])
{
    uint32_t n = tensor_nelems(prompt);
    double start = now();
    for (int i = 0; i < TIMES; i++)
    {
        int32_t text[LENGTH + 1];
        memcpy(text, tensor_data_int32(prompt), n * sizeof(int32_t));
        tensor_pool_zero(pool);
        if (nn_generate(pool, net, memory, text, n, LENGTH + 1, -1, &(tensor_pick_t){.temperature = TEMPERATURE}) == 0)
        {
            return 0;
        }
        if (i == 0)
        {
            memcpy(tokens, text, sizeof(text));
        }
    }
    return (now() - start) / (TIMES * (LENGTH + 1 - n));
}

static double file_size(const char *path)
{
    FILE *f = fopen(path, "rb");
    double size = f && fseek(f, 0, SEEK_END) == 0 ? (double)ftell(f) : 0;
    if (f != NULL)
    {
        fclose(f);
    }
    return size;
}

int main(int argc, char **argv)
{
    if (argc < 5)
    {
        fprintf(stderr, "usage: %s <saved network> <saved tokenizer> <folder to save in> <book> ...\n", argv[0]);
        return EXIT_FAILURE;
    }
    tensor_pool_t *data = tensor_pool_create((size_t)512 * 1024 * 1024);
    tensor_pool_t *params = tensor_pool_create((size_t)128 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)512 * 1024 * 1024);
    if (data == NULL || params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    books_t books;
    tensor_bpe_t *bpe = tensor_bpe_load(data, argv[2]);
    nn_t *original = nn_load(data, NULL, argv[1]);
    if (bpe == NULL || original == NULL || !books_load(data, argc - 4, argv + 4, &books))
    {
        return EXIT_FAILURE;
    }
    tensor_t *text = tensor_bpe_encode(data, bpe, books.test, books.ntest), *prompt = tensor_bpe_encode(data, bpe, PROMPT, strlen(PROMPT));
    if (text == NULL || prompt == NULL || tensor_nelems(text) <= BATCHES * BATCH * LENGTH)
    {
        fprintf(stderr, "the books are too short\n");
        return EXIT_FAILURE;
    }
    if (!show_block(step, tensor_data(nn_weight(original, 0))))
    {
        fprintf(stderr, "packing a block failed\n");
        return EXIT_FAILURE;
    }

    // Plan ahead, as in the lazy example
    bool gpu = tensor_use_gpu(true) && tensor_pool_gpu(step) && tensor_pool_gpu(params);
    tensor_pool_lazy(step, TENSOR_LAZY_REUSE | TENSOR_LAZY_BATCH);
    uint32_t batches = gpu ? (tensor_nelems(text) - 1) / (BATCH * LENGTH) : BATCHES;
    static const struct
    {
        const char *name, *file;
        tensor_dtype_t dtype;
    } ways[] = {
        {"float32", NULL, TENSOR_FLOAT32}, // The original
        {"float16", "float16", TENSOR_FLOAT16},
        {"8 bits", "q8", TENSOR_Q8},
        {"4 bits", "q4", TENSOR_Q4},
    };
    enum
    {
        WAYS = sizeof(ways) / sizeof(ways[0])
    };
    static int32_t tokens[WAYS][LENGTH + 1];
    float losses[WAYS];
    printf("\nThe whole network, tested on %u tokens%s:\n\n", batches * BATCH * LENGTH, gpu ? " with the GPU" : "");
    printf("  weights      file   test loss  perplexity   to read %d tokens   to write one\n", BATCH * LENGTH);
    for (int i = 0; i < WAYS; i++)
    {
        char path[1024];
        bool ok = true;
        snprintf(path, sizeof(path), "%s", argv[1]);
        if (ways[i].file != NULL)
        {
            snprintf(path, sizeof(path), "%s/books-%s.gguf", argv[3], ways[i].file);
            ok = nn_save_as(original, path, ways[i].dtype);
        }
        tensor_pool_zero(params);
        nn_t *net = ok ? nn_load(params, tensor_math_rand_generator_create(params, 1), path) : NULL;
        nn_memory_t *memory = net ? nn_memory_create(params, net) : NULL;
        if (memory == NULL)
        {
            return EXIT_FAILURE;
        }
        double reading = 0;
        losses[i] = test(step, net, tensor_data_int32(text), batches, &reading);
        double time = write_texts(step, net, memory, prompt, tokens[i]);
        printf("  %-7s  %5.1f MB   %9.4f  %10.1f  %16.1f ms  %10.2f ms\n", ways[i].name, file_size(path) / 1e6, losses[i], exp(losses[i]), reading * 1e3, time * 1e3);
        fflush(stdout);
        if (isnan(losses[i]) || time == 0)
        {
            fprintf(stderr, "using the network failed\n");
            return EXIT_FAILURE;
        }
    }
    for (int i = 0; i < WAYS; i++)
    {
        char *words = tensor_bpe_decode(data, bpe, tokens[i], SHOW);
        printf("\n-------- %s\n\n%s\n", ways[i].name, words ? words : "");
    }

    // 4 bits should only be a little worse
    bool ok = fabsf(losses[1] - losses[0]) < 0.01f && fabsf(losses[2] - losses[0]) < 0.01f && fabsf(losses[3] - losses[0]) < 0.05f;
    printf("\nThe test losses are %s\n", ok ? "all close" : "TOO DIFFERENT");
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
