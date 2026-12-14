#ifndef TENSOR_MATH_H
#define TENSOR_MATH_H

#include <stdint.h>
#include "base.h"

///////////////////////////////////////////////////////////////////////////////

// Opaque random number generator
typedef struct tensor_math_rand_generator_instance tensor_math_rand_generator_t;

///////////////////////////////////////////////////////////////////////////////

/**
 * Create a random number generator with a seed value
 *
 * The generator is splitmix64: fast, and the same seed always gives the same
 * sequence, which makes training runs repeatable.
 *
 * @param pool         Memory pool
 * @param seed         Starting value, or zero to seed with the current time
 * @return             A random number generator, or NULL on error
 */
tensor_math_rand_generator_t *tensor_math_rand_generator_create(tensor_pool_t *pool, uint64_t seed);

/**
 * Return a random number between 0 and UINT64_MAX
 */
uint64_t tensor_math_rand_uint64(tensor_math_rand_generator_t *generator);

/**
 * Return a random number in the open interval (0.0, 1.0)
 */
double tensor_math_rand_float64(tensor_math_rand_generator_t *generator);

/**
 * Return a random number from a normal distribution
 *
 * @param generator    Random number generator
 * @param mean         Mean of the distribution
 * @param stddev       Standard deviation of the distribution
 * @return             A normally-distributed random number
 */
double tensor_math_randn_float64(tensor_math_rand_generator_t *generator, double mean, double stddev);

#endif
