#include <math.h>
#include <limits.h>
#include <time.h>
#include "tensor_private.h"

#define TENSOR_PI 3.14159265358979323846

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

/**
 * Create a random number generator with a seed value.
 */
tensor_math_rand_generator_t *tensor_math_rand_generator_create(tensor_pool_t *pool, uint64_t seed)
{
    assert(pool);

    // Allocate the random number generator
    tensor_math_rand_generator_t *generator = tensor_pool_alloc(pool, sizeof(tensor_math_rand_generator_t), NULL);
    if (generator == NULL)
    {
        return NULL;
    }

    // Initialize the random number generator
    if (seed == 0)
    {
        time_t t = time(NULL);
        generator->seed = (uint64_t)t;
    }
    else
    {
        generator->seed = seed;
    }

    // Initialize the cached value
    generator->cached = NAN;

    // Return success
    return generator;
}

// Generate a uint64 random number between 0 and UINT64_MAX using a generator seed
uint64_t tensor_math_rand_uint64(tensor_math_rand_generator_t *generator)
{
    assert(generator);

    generator->seed = generator->seed + 0x9E3779B97F4A7C15;
    uint64_t value = generator->seed;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB;
    value = value ^ (value >> 31);
    return value;
}

// Generate a random number in the open interval (0.0, 1.0), using the top
// 53 bits (a double's precision). Never 0, so log() in randn is safe.
double tensor_math_rand_float64(tensor_math_rand_generator_t *generator)
{
    return ((double)(tensor_math_rand_uint64(generator) >> 11) + 0.5) / 9007199254740992.0;
}

// Generate a normalized random number using the box-muller method
double tensor_math_randn_float64(tensor_math_rand_generator_t *generator, double mean, double stddev)
{
    assert(generator);

    double value;
    if (!isnan(generator->cached))
    {
        value = generator->cached;
        generator->cached = NAN;
    }
    else
    {
        double x = tensor_math_rand_float64(generator);
        double y = tensor_math_rand_float64(generator);
        double r = sqrt(-2.0 * log(x));
        double z1 = r * cos(2.0 * TENSOR_PI * y);
        double z2 = r * sin(2.0 * TENSOR_PI * y);
        value = z1;
        generator->cached = z2;
    }
    return value * stddev + mean;
}
