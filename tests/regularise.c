// Checks dropout and weight decay.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <tensor/tensor.h>
#include <tensor/nn.h>

#define N 10000

static int failures = 0;

static void check(const char *name, bool ok)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    failures += !ok;
}

int main(void)
{
    tensor_pool_t *pool = tensor_pool_create(4 << 20);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(pool, 1);
    tensor_t *ones = tensor_vec(pool, N, NULL);
    for (int i = 0; i < N; i++)
    {
        tensor_data(ones)[i] = 1.0f;
    }

    // About 30% dropped, and the rest scaled up so the mean stays about 1. The
    // margins are over 4 standard deviations.
    tensor_t *d = tensor_dropout(pool, rng, ones, 0.3f);
    int zeros = 0, scaled = 0;
    for (int i = 0; i < N; i++)
    {
        zeros += tensor_data(d)[i] == 0;
        scaled += fabsf(tensor_data(d)[i] - 1.0f / 0.7f) < 1e-6f;
    }
    check("dropout: values are zero or scaled", zeros + scaled == N);
    check("dropout: drops the right fraction", abs(zeros - 3000) < 200);
    check("dropout: keeps the mean", fabsf(tensor_item(tensor_mean(pool, d)) - 1.0f) < 0.03f);

    // p = 0 changes nothing, and p must be in range
    tensor_t *same = tensor_dropout(pool, rng, ones, 0);
    check("dropout: p = 0 keeps everything", tensor_item(tensor_sum(pool, same)) == N);
    check("dropout: rejects p = 1", tensor_dropout(pool, rng, ones, 1) == NULL);

    // In a network, dropout is on only for training
    nn_t *net = nn_create(pool, rng);
    nn_dropout(net, 0.5f);
    tensor_t *x = tensor_reshape(pool, ones, (uint32_t[]){1, N, 0});
    check("nn_forward: dropout off", tensor_item(tensor_sum(pool, nn_forward(pool, net, x))) == N);
    tensor_t *y = nn_forward_train(pool, net, x);
    int dropped = 0;
    for (int i = 0; i < N; i++)
    {
        dropped += tensor_data(y)[i] == 0;
    }
    check("nn_forward_train: dropout on", abs(dropped - 5000) < 250);

    // param -= lr * decay * param, leaving the gradient alone
    tensor_t *p = tensor_param(pool, tensor_vec(pool, 2, (float[]){2.0f, -4.0f}));
    tensor_grad(p)[0] = 3.0f;
    tensor_weight_decay(&p, 1, 0.1f, 0.5f);
    check("weight decay", fabsf(tensor_data(p)[0] - 1.9f) < 1e-6f && fabsf(tensor_data(p)[1] + 3.8f) < 1e-6f && tensor_grad(p)[0] == 3.0f);

    tensor_pool_destroy(pool);
    return failures ? 1 : 0;
}
