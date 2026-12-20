// Turning scores into chances, picking one of them, and learning from what happened. The
// scores are for tomorrow's weather: sun, cloud or rain.

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>

#define KINDS 3
#define PICKS 1000
#define DAYS 10
#define LEARNING_RATE 1.0f

static const char *const names[KINDS] = {"sun", "cloud", "rain"};

static void print_row(const char *name, const float *values)
{
    printf("%-16s", name);
    for (uint32_t i = 0; i < KINDS; i++)
    {
        printf("%8.3f", values[i]);
    }
    printf("\n");
}

// Pick the weather many times, and print how often it was each kind
static void print_picks(tensor_pool_t *pool, tensor_math_rand_generator_t *rng, const float *values, float temperature)
{
    // The same scores in every row, as each row gives one pick
    tensor_t *rows = tensor_add(pool, tensor_mat(pool, PICKS, KINDS, NULL), tensor_vec(pool, KINDS, values));
    const int32_t *picked = tensor_data_int32(tensor_sample(pool, rng, rows, temperature));
    uint32_t counts[KINDS] = {0};
    for (uint32_t i = 0; i < PICKS; i++)
    {
        counts[picked[i]]++;
    }
    printf("temperature %.1f ", temperature);
    for (uint32_t i = 0; i < KINDS; i++)
    {
        printf("%8u", counts[i]);
    }
    printf("\n");
}

// The loss for each kind of weather that it could turn out to be, and which way to change the
// scores
static bool print_loss(tensor_pool_t *pool, const float *values, int32_t happened)
{
    tensor_t *scores = tensor_param(pool, tensor_mat(pool, 1, KINDS, values));
    tensor_t *label = tensor_create_int32(pool, (uint32_t[]){1, 0}, &happened);
    tensor_t *loss = tensor_cross_entropy(pool, scores, label);
    if (!tensor_backward(loss))
    {
        fprintf(stderr, "backward failed\n");
        return false;
    }
    const float *gradients = tensor_grad(scores);
    printf("%-8s%8.3f%8.3f%8.3f%8.3f\n", names[happened], tensor_item(loss), gradients[0], gradients[1], gradients[2]);
    return true;
}

// Learn the scores from ten days of weather
static bool learn(tensor_pool_t *params, tensor_pool_t *step)
{
    const int32_t weather[DAYS] = {0, 0, 1, 0, 2, 0, 1, 0, 1, 0};
    tensor_t *labels = tensor_create_int32(params, (uint32_t[]){DAYS, 0}, weather);
    tensor_t *scores = tensor_param(params, tensor_vec(params, KINDS, NULL));
    for (uint32_t i = 0; i <= 100; i++)
    {
        tensor_pool_zero(step);
        tensor_t *rows = tensor_add(step, tensor_mat(step, DAYS, KINDS, NULL), scores);
        tensor_t *loss = tensor_cross_entropy(step, rows, labels);
        if (!tensor_backward(loss))
        {
            fprintf(stderr, "backward failed\n");
            return false;
        }
        if (i == 0 || i == 1 || i == 10 || i == 100)
        {
            const float *chances = tensor_data(tensor_softmax(step, scores));
            printf("step %3u  loss %.4f  chances %.3f %.3f %.3f\n", i, tensor_item(loss), chances[0], chances[1], chances[2]);
        }
        tensor_sgd(&scores, 1, LEARNING_RATE);
    }
    return true;
}

int main(void)
{
    tensor_pool_t *params = tensor_pool_create(64 * 1024);
    tensor_pool_t *pool = tensor_pool_create(1024 * 1024);
    tensor_math_rand_generator_t *rng = tensor_math_rand_generator_create(params, 1);

    // From scores to chances
    const float values[KINDS] = {2, 1, -1};
    tensor_t *scores = tensor_mat(pool, 1, KINDS, values);
    tensor_t *higher = tensor_add(pool, scores, tensor_vec(pool, KINDS, (float[]){5, 5, 5}));
    printf("%-16s%8s%8s%8s\n", "", names[0], names[1], names[2]);
    print_row("scores", values);
    print_row("chances", tensor_data(tensor_softmax(pool, scores)));
    print_row("scores + 5", tensor_data(higher));
    print_row("chances", tensor_data(tensor_softmax(pool, higher)));
    printf("the likeliest is %s\n", names[tensor_data_int32(tensor_argmax(pool, scores))[0]]);

    // Pick one, with each temperature
    printf("\npicked, of %d\n", PICKS);
    const float temperatures[] = {0, 0.5f, 1, 2};
    for (uint32_t i = 0; i < 4; i++)
    {
        print_picks(pool, rng, values, temperatures[i]);
    }

    // How wrong the scores were, once the weather is known
    printf("\n%-8s%8s  gradients\n", "it was", "loss");
    for (int32_t i = 0; i < KINDS; i++)
    {
        if (!print_loss(pool, values, i))
        {
            return EXIT_FAILURE;
        }
    }

    printf("\n%d days: 6 of sun, 3 of cloud, 1 of rain\n", DAYS);
    if (!learn(params, pool))
    {
        return EXIT_FAILURE;
    }

    tensor_pool_destroy(pool);
    tensor_pool_destroy(params);
    return EXIT_SUCCESS;
}
