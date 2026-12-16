#include <math.h>
#include <stdio.h>
#include <string.h>
#include "finetune.h"

#define CLIP 1.0f // The largest size of the gradients

///////////////////////////////////////////////////////////////////////////////
// TEXT

bool text_create(tensor_pool_t *pool, text_t *text, uint32_t max)
{
    *text = (text_t){.max = max};
    text->tokens = tensor_pool_alloc(pool, (size_t)max * sizeof(int32_t), NULL);
    text->learn = tensor_pool_alloc(pool, (size_t)max * sizeof(bool), NULL);
    return text->tokens != NULL && text->learn != NULL;
}

bool text_add(text_t *text, tensor_bpe_t *bpe, const char *letters, size_t size, bool learn)
{
    // Making tokens needs several times as much room as the letters
    tensor_pool_t *work = tensor_pool_create(size * 16 + 64 * 1024);
    tensor_t *t = work ? tensor_bpe_encode(work, bpe, letters, size) : NULL;
    uint32_t n = t ? tensor_nelems(t) : 0;
    bool ok = n > 0 && n <= text->max - text->size;
    if (ok)
    {
        memcpy(text->tokens + text->size, tensor_data_int32(t), n * sizeof(int32_t));
        memset(text->learn + text->size, learn, n * sizeof(bool));
        text->size += n;
    }
    else
    {
        fprintf(stderr, "too much text\n");
    }
    tensor_pool_destroy(work);
    return ok;
}

bool text_end(text_t *text, tensor_bpe_t *bpe)
{
    if (text->size == text->max)
    {
        return false;
    }
    text->tokens[text->size] = tensor_bpe_end(bpe);
    text->learn[text->size++] = true;
    return true;
}

///////////////////////////////////////////////////////////////////////////////
// LOSS

// Read n pieces of text at once, each starting at one of the positions, and return
// the mean loss for guessing the next token
static tensor_t *text_loss(tensor_pool_t *pool, nn_t *net, const text_t *text, const uint32_t *starts, uint32_t n, bool training)
{
    tensor_t *x = tensor_create_int32(pool, (uint32_t[]){n, LENGTH, 0}, NULL);
    tensor_t *y = tensor_create_int32(pool, (uint32_t[]){n * LENGTH, 0}, NULL);
    if (x == NULL || y == NULL)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < n * LENGTH; i++)
    {
        uint32_t at = starts[i / LENGTH] + i % LENGTH;
        tensor_data_int32(x)[i] = text->tokens[at];
        tensor_data_int32(y)[i] = text->learn[at + 1] ? text->tokens[at + 1] : TENSOR_IGNORE;
    }
    tensor_t *scores = training ? nn_forward_train(pool, net, x) : nn_forward(pool, net, x);
    return scores ? tensor_cross_entropy(pool, tensor_reshape(pool, scores, (uint32_t[]){n * LENGTH, tensor_dim(scores, 2), 0}), y) : NULL;
}

double text_test(tensor_pool_t *pool, nn_t *net, tensor_bpe_t *bpe, const text_t *text, double *letters)
{
    double loss = 0, read = 0;
    for (uint32_t at = 0; at + LENGTH < text->size; at += LENGTH)
    {
        tensor_pool_zero(pool);
        tensor_t *t = text_loss(pool, net, text, &at, 1, false);
        if (!tensor_run(t))
        {
            return NAN;
        }
        loss += (double)tensor_item(t) * LENGTH;
        for (uint32_t i = 1; i <= LENGTH; i++)
        {
            uint32_t size = 0;
            tensor_bpe_token(bpe, text->tokens[at + i], &size);
            read += size;
        }
    }
    *letters += read;
    return loss / read / log(2); // One bit is a loss of log(2)
}

///////////////////////////////////////////////////////////////////////////////
// TRAINING

// It climbs in a straight line for the first twentieth of the steps, then falls
// along a cosine: see books_gpt
static float learning_rate(uint32_t step, uint32_t steps, float rate)
{
    uint32_t warmup = steps / 20 + 1;
    if (step < warmup)
    {
        return rate * (step + 1) / warmup;
    }
    float done = (float)(step - warmup) / (steps - warmup);
    return rate * 0.5f * (1 + cosf(3.14159265f * done));
}

double text_train(tensor_pool_t *pool, nn_t *net, tensor_math_rand_generator_t *rng, const text_t *text, training_t *training, uint32_t until)
{
    if (text->size <= LENGTH + 1)
    {
        fprintf(stderr, "not enough text\n");
        return NAN;
    }
    double total = 0;
    const uint32_t from = training->done;
    for (; training->done < until; training->done++)
    {
        uint32_t starts[BATCH];
        for (uint32_t j = 0; j < BATCH; j++)
        {
            starts[j] = (uint32_t)(tensor_math_rand_uint64(rng) % (text->size - LENGTH));
        }
        tensor_pool_zero(pool);
        tensor_t *loss = text_loss(pool, net, text, starts, BATCH, true);
        if (!tensor_backward(loss) || !isfinite(nn_clip_grad(net, CLIP)) || !nn_adam(net, learning_rate(training->done, training->steps, training->rate)))
        {
            fprintf(stderr, "training failed\n");
            return NAN;
        }
        total += tensor_item(loss);
        training->peak = tensor_pool_peak(pool) > training->peak ? tensor_pool_peak(pool) : training->peak;
    }
    return total / (until - from);
}
