#ifndef TENSOR_BASE_H
#define TENSOR_BASE_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

///////////////////////////////////////////////////////////////////////////////

// Opaque memory pool
typedef struct tensor_pool_instance tensor_pool_t;

///////////////////////////////////////////////////////////////////////////////
// POOL

/**
 * Create a new memory pool
 *
 * A pool is a fixed block of memory which tensors are carved out of. There is
 * no per-tensor free: you reset or destroy the whole pool. A training loop
 * typically uses two pools: one for the parameters, which lives for the whole
 * run, and one for each step's intermediate tensors, which is reset with
 * tensor_pool_zero after every step.
 *
 * @param memsize     The size of the memory pool in bytes
 * @return            The memory pool, or NULL if it could not be created
 */
tensor_pool_t *tensor_pool_create(size_t memsize);

/**
 * Destroy a memory pool, freeing all resources
 *
 * @param pool        The memory pool
 */
void tensor_pool_destroy(tensor_pool_t *pool);

/**
 * Reset a memory pool, so its memory can be reused
 *
 * Every tensor allocated from the pool is invalid afterwards.
 *
 * @param pool        The memory pool
 */
void tensor_pool_zero(tensor_pool_t *pool);

/**
 * Allocate zeroed memory from the memory pool
 *
 * @param pool        The memory pool
 * @param size        The size of the memory allocation in bytes
 * @param id          Set to a unique identifier for the allocation, or NULL
 * @return            A pointer to the memory, or NULL when the pool is full
 */
void *tensor_pool_alloc(tensor_pool_t *pool, size_t size, uint32_t *id);

/**
 * Turn the GPU on or off. In a build with CTENSOR_METAL it starts on, and large
 * matrix multiplies run there. The results can differ slightly in rounding.
 *
 * @return            true if the GPU is on. It's false for a build without
 *                    CTENSOR_METAL, or a computer without a suitable GPU: then
 *                    everything runs on the CPU.
 */
bool tensor_use_gpu(bool on);

// The operations which can run on the GPU, forwards and backwards. The last two
// are so simple that they only run there with TENSOR_LAZY_BATCH.
#define TENSOR_GPU_MATMUL 1u
#define TENSOR_GPU_SOFTMAX 2u
#define TENSOR_GPU_CROSS_ENTROPY 4u
#define TENSOR_GPU_LAYERNORM 8u
#define TENSOR_GPU_ELEMENTWISE 16u // Add, subtract, multiply, relu and gelu
#define TENSOR_GPU_TRANSPOSE 32u
#define TENSOR_GPU_ALL 63u

/**
 * Choose which operations run on the GPU, to compare them or to find a mistake:
 *
 *     tensor_use_gpu_for(TENSOR_GPU_MATMUL | TENSOR_GPU_SOFTMAX);
 *
 * tensor_use_gpu(true) is the same as TENSOR_GPU_ALL, and false is the same as 0.
 *
 * @return            true if any are on, as tensor_use_gpu
 */
bool tensor_use_gpu_for(uint32_t operations);

/**
 * Check whether the GPU can use the tensors in a pool. A pool which is too large
 * for the GPU still works, but everything in it runs on the CPU.
 *
 * @param pool        The memory pool
 * @return            true if the GPU can use the pool's memory, whether or not
 *                    it's turned on
 */
bool tensor_pool_gpu(tensor_pool_t *pool);

/**
 * Return the total size of the memory pool in bytes
 */
size_t tensor_pool_size(tensor_pool_t *pool);

/**
 * Return the used size of the memory pool in bytes
 */
size_t tensor_pool_used(tensor_pool_t *pool);

/**
 * Return the most that has been used at once, in bytes, since the pool was
 * created or zeroed. It's how large the pool needed to be.
 */
size_t tensor_pool_peak(tensor_pool_t *pool);

/**
 * Choose whether the results of operations in this pool get gradients, which
 * tensor_backward needs. They start on. Turn them off to use or test a network,
 * rather than train it, and it takes about half of the memory. nn_forward does
 * this by itself.
 *
 * @return            Whether they were on before, to put it back afterwards
 */
bool tensor_pool_use_grad(tensor_pool_t *pool, bool on);

#define TENSOR_LAZY_LIST 1u  // Put operations in a list, to run later
#define TENSOR_LAZY_REUSE 2u // Use the memory of a result again after its last use
#define TENSOR_LAZY_PRINT 4u // Print the list before running it
#define TENSOR_LAZY_CHECK 8u // Fill memory with NAN after its last use, to find mistakes
#define TENSOR_LAZY_BATCH 16u // Send operations to the GPU together, not one at a time

/**
 * Choose when the operations in this pool run. At first they run straight away.
 * With any of these flags, they're only put in a list. tensor_backward runs the
 * whole list, forwards and then backwards, and tensor_run only runs it forwards:
 *
 *     tensor_pool_lazy(pool, TENSOR_LAZY_REUSE);
 *     tensor_t *loss = ...;
 *     tensor_backward(loss);
 *
 * Until then, results have a shape but no values. With TENSOR_LAZY_REUSE, only
 * the result which is run, and those given to tensor_keep, can be read
 * afterwards. Operations which pick numbers, such as tensor_argmax, always run
 * straight away, so their inputs must have been run.
 *
 * With TENSOR_LAZY_BATCH, the CPU only waits for the GPU at the end of the list,
 * and simple operations are worth sending too. It does nothing without a GPU, or
 * when the whole list is too little work to be worth sending.
 *
 * @param flags       Any of the above, or zero to run operations straight away
 * @return            The flags from before, to put them back afterwards
 */
uint32_t tensor_pool_lazy(tensor_pool_t *pool, uint32_t flags);

/**
 * Free everything allocated since tensor_pool_used returned this size, and keep
 * what was there before. For work which is only needed for a moment:
 *
 *     size_t used = tensor_pool_used(pool);
 *     ... make some tensors, and copy out the answer ...
 *     tensor_pool_rewind(pool, used);
 */
void tensor_pool_rewind(tensor_pool_t *pool, size_t used);

///////////////////////////////////////////////////////////////////////////////
// DEBUG

/*
 * Print an expression and panic
 */
void tensor_panic(const char *file, int line, const char *expr);

/*
 * Print a debug message
 */
void tensor_printf(const char *file, int line, const char *fmt, ...);

#ifdef assert
#undef assert
#endif

#ifndef NDEBUG
#define debug(...) \
    tensor_printf(__FILE__, __LINE__, __VA_ARGS__)
#define assert(e) \
    ((void)((e) ? 0 : (tensor_panic(__FILE__, __LINE__, #e), 0)))
#else
#define debug(...)
#define assert(e) ((void)0)
#endif

#endif
