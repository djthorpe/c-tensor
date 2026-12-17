// Train a GPT on books, and save it along with its tokenizer.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <tensor/bpe.h>
#include <tensor/nn.h>
#include <tensor/tensor.h>
#include "../tokens/books.h"
#include "books_gpt.h"

#define TOKENS 4096
#define WIDTH 256     // Numbers for each token, all the way through
#define HEADS 4
#define LAYERS 4
#define DROPOUT 0.1f
#define BATCH 16      // Pieces of text in each step, each of LENGTH tokens
#define STEPS 8000
#define LEARNING_RATE 1e-3f // The highest it gets to
#define WARMUP (STEPS / 20) // Steps to get there
#define DECAY 0.1f          // Weight decay
#define CLIP 1.0f           // The largest size of the gradients

#define REPORT (STEPS / 10) // Steps between reports
#define PROMPT "It was a dark night, and"
#define SAMPLE 60           // Tokens to write each time

static double now(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static nn_t *create(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, uint32_t count)
{
    nn_t *net = nn_create(pool, rng);
    nn_tokens(net, count, WIDTH, LENGTH);
    for (int i = 0; i < LAYERS; i++)
    {
        nn_dropout(net, DROPOUT);
        nn_transformer(net, WIDTH, HEADS);
    }
    nn_dropout(net, DROPOUT);
    nn_layernorm(net, WIDTH);
    nn_linear(net, WIDTH, count);
    return net;
}

// The learning rate for a step: it climbs in a straight line, then falls along
// a cosine, slowly at first, then faster, then slowly again
static float learning_rate(int step)
{
    if (step < WARMUP)
    {
        return LEARNING_RATE * (step + 1) / WARMUP;
    }
    float done = (float)(step - WARMUP) / (STEPS - WARMUP);
    return LEARNING_RATE * 0.5f * (1 + cosf(3.14159265f * done));
}

// Read n pieces of text at once, each starting at one of the positions, and
// return the mean loss for guessing the next token everywhere
static tensor_t *text_loss(tensor_pool_t *pool, nn_t *net, const int32_t *text, const uint32_t *starts, uint32_t n, bool training)
{
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){n, LENGTH, 0}, NULL);
    tensor_t *y = tensor_create_int32(pool, (uint32_t[]){n * LENGTH, 0}, NULL);
    if (x == NULL || y == NULL)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < n; i++)
    {
        // The answers are the same text, one token later
        memcpy(tensor_data_int32(x) + i * LENGTH, text + starts[i], LENGTH * sizeof(int32_t));
        memcpy(tensor_data_int32(y) + i * LENGTH, text + starts[i] + 1, LENGTH * sizeof(int32_t));
    }
    tensor_t *logits = training ? nn_forward_train(pool, net, x) : nn_forward(pool, net, x);
    if (logits == NULL)
    {
        return NULL;
    }
    return tensor_cross_entropy(pool, tensor_reshape(pool, logits, (uint32_t[]){n * LENGTH, tensor_dim(logits, 2), 0}), y);
}

// The mean loss over the whole of a text, or NAN on error
static float test(tensor_pool_t *pool, nn_t *net, const int32_t *text, uint32_t size)
{
    double total = 0;
    uint32_t batches = 0;
    for (uint32_t at = 0; at + BATCH * LENGTH < size; at += BATCH * LENGTH)
    {
        uint32_t starts[BATCH];
        for (uint32_t i = 0; i < BATCH; i++)
        {
            starts[i] = at + i * LENGTH;
        }
        tensor_pool_zero(pool);
        tensor_t *loss = text_loss(pool, net, text, starts, BATCH, false);
        if (loss == NULL)
        {
            return NAN;
        }
        total += tensor_item(loss);
        batches++;
    }
    return (float)(total / batches);
}

// Carry on from some text, and print it all
static bool write_text(tensor_pool_t *pool, nn_t *net, tensor_bpe_t *bpe, const char *prompt, uint32_t size)
{
    tensor_pool_zero(pool);
    int32_t tokens[LENGTH + 1];
    tensor_t *t = tensor_bpe_encode(pool, bpe, prompt, strlen(prompt));
    if (t == NULL || tensor_nelems(t) + size > LENGTH + 1)
    {
        return false;
    }
    uint32_t n = tensor_nelems(t);
    memcpy(tokens, tensor_data_int32(t), n * sizeof(int32_t));
    n = nn_generate(pool, net, NULL, tokens, n, n + size, -1, &(tensor_pick_t){.temperature = 0.8f});
    char *text = n > 0 ? tensor_bpe_decode(pool, bpe, tokens, n) : NULL;
    if (text == NULL)
    {
        return false;
    }
    printf("%s\n", text);
    return true;
}

// How good a guess would be, only knowing how common each token is
static float baseline(tensor_pool_t *pool, const int32_t *train, uint32_t ntrain, const int32_t *text, uint32_t size, uint32_t count)
{
    uint32_t *seen = tensor_pool_alloc(pool, count * sizeof(uint32_t), NULL);
    if (seen == NULL)
    {
        return NAN;
    }
    for (uint32_t i = 0; i < count; i++)
    {
        seen[i] = 1; // So that none is impossible
    }
    for (uint32_t i = 0; i < ntrain; i++)
    {
        seen[train[i]]++;
    }
    double total = 0;
    for (uint32_t i = 0; i < size; i++)
    {
        total -= log((double)seen[text[i]] / (ntrain + count));
    }
    return (float)(total / size);
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        fprintf(stderr, "usage: %s <network to save> <tokenizer to save> <text file> ...\n", argv[0]);
        return EXIT_FAILURE;
    }
    tensor_pool_t *data = tensor_pool_create((size_t)4 * BOOKS_MAX);
    tensor_pool_t *params = tensor_pool_create((size_t)512 * 1024 * 1024);
    tensor_pool_t *step = tensor_pool_create((size_t)4 * 1024 * 1024 * 1024);
    books_t books;
    if (data == NULL || params == NULL || step == NULL)
    {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    if (!books_load(data, argc - 3, argv + 3, &books))
    {
        return EXIT_FAILURE;
    }

    // Turn the books into tokens
    tensor_bpe_t *bpe = tensor_bpe_train(data, books.train, books.ntrain, TOKENS);
    tensor_t *train = bpe ? tensor_bpe_encode(data, bpe, books.train, books.ntrain) : NULL;
    tensor_t *held = bpe ? tensor_bpe_encode(data, bpe, books.test, books.ntest) : NULL;
    if (train == NULL || held == NULL)
    {
        return EXIT_FAILURE;
    }
    uint32_t ntrain = tensor_nelems(train), ntest = tensor_nelems(held), count = tensor_bpe_count(bpe);
    printf("%u tokens to learn from, %u kept back for testing\n\n", ntrain, ntest);
    if (ntrain <= LENGTH || ntest <= BATCH * LENGTH)
    {
        fprintf(stderr, "not enough text: it needs more than %d tokens to learn from, and more than %d for testing\n", LENGTH, BATCH * LENGTH);
        return EXIT_FAILURE;
    }

    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);
    nn_t *net = create(params, rng, count);
    nn_print(net);
    float guess = baseline(data, tensor_data_int32(train), ntrain, tensor_data_int32(held), ntest, count);
    if (!tensor_use_gpu(true))
    {
        printf("\nThere's no GPU to use, so this will take hours. On a Mac with Apple silicon, add CTENSOR_METAL=ON\n");
    }
    printf("\nGuessing from how common each token is: test loss %.3f, perplexity %.0f\n\n", guess, exp(guess));
    fflush(stdout);

    double start = now(), total = 0;
    float test_loss = NAN;
    for (int i = 0; i < STEPS; i++)
    {
        // Read from anywhere in the books
        uint32_t starts[BATCH];
        for (uint32_t j = 0; j < BATCH; j++)
        {
            starts[j] = (uint32_t)(tensor_math_rand_uint64(rng) % (ntrain - LENGTH));
        }
        tensor_pool_zero(step);
        tensor_t *loss = text_loss(step, net, tensor_data_int32(train), starts, BATCH, true);
        float lr = learning_rate(i);
        if (loss == NULL || !tensor_backward(loss) || !isfinite(nn_clip_grad(net, CLIP)))
        {
            fprintf(stderr, "training failed\n");
            return EXIT_FAILURE;
        }
        nn_weight_decay(net, lr, DECAY);
        if (!nn_adam(net, lr))
        {
            fprintf(stderr, "training failed\n");
            return EXIT_FAILURE;
        }
        total += tensor_item(loss);
        if ((i + 1) % REPORT == 0)
        {
            test_loss = test(step, net, tensor_data_int32(held), ntest);
            printf("step %5d  %4.1f minutes  train loss %.3f  test loss %.3f  perplexity %.0f\n  ", i + 1, (now() - start) / 60, total / REPORT, test_loss, exp(test_loss));
            if (isnan(test_loss) || !write_text(step, net, bpe, PROMPT, SAMPLE))
            {
                fprintf(stderr, "training failed\n");
                return EXIT_FAILURE;
            }
            fflush(stdout);
            total = 0;
        }
    }
    if (test_loss >= guess - 1)
    {
        fprintf(stderr, "it has learned too little to be worth saving\n");
        return EXIT_FAILURE;
    }

    // Only now, so that a run which is stopped early isn't mistaken for a whole
    // one. A network from an earlier run might not match this tokenizer, so take
    // it away first. If saving fails, it's then clear that there's no network.
    remove(argv[1]);
    bool saved = tensor_bpe_save(bpe, argv[2]) && nn_save(net, argv[1]);
    tensor_pool_destroy(step);
    tensor_pool_destroy(params);
    tensor_pool_destroy(data);
    return saved ? EXIT_SUCCESS : EXIT_FAILURE;
}
