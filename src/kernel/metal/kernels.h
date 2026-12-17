#ifndef TENSOR_PRIVATE_METAL_KERNELS_H
#define TENSOR_PRIVATE_METAL_KERNELS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <tensor/tensor.h>

// The GPU in a Mac, through Apple's Metal. Only in builds with CTENSOR_METAL.
// In others, or when there's no suitable GPU, these all return false or NULL,
// and the CPU does the work. The check for CTENSOR_METAL is only made here, so
// the code which calls these doesn't need one.

#ifdef CTENSOR_METAL

// Choose which operations use the GPU, as tensor_use_gpu_for. Returns true if
// any do.
bool metal_enable(uint32_t operations);

// Allocate memory which the CPU and the GPU can both use, so that nothing has to
// be copied between them. Returns NULL if it can't.
void *metal_alloc(size_t size);

// Free memory from metal_alloc. Returns false if it came from somewhere else.
bool metal_free(void *mem);

// Returns true if the GPU can use this memory: it's from metal_alloc
bool metal_has(const void *mem, size_t size);

// As cpu_matmul, for a batch of matrices one after another. Waits for the
// result, unless there's a batch. Returns false, without changing out, if the GPU can't be used: it's
// turned off, or the memory isn't from metal_alloc.
bool metal_matmul(uint32_t batch, uint32_t n, uint32_t k, uint32_t m,
                  const float *a, bool ta, const float *b, bool tb,
                  float *out, bool acc);

// As cpu_matmul_packed. Waits for the result, unless there's a batch.
bool metal_matmul_packed(uint32_t n, uint32_t k, uint32_t m, const float *a, tensor_dtype_t dtype, const void *b, bool tb, float *out);

// As the cpu_ functions with the same names. Like metal_matmul, they wait for the
// result unless there's a batch, and return false without changing anything if the
// GPU can't be used. The loss and its gradient are in the GPU's memory too.
bool metal_softmax(uint32_t rows, uint32_t cols, const float *a, float *out);
bool metal_softmax_backward_acc(uint32_t rows, uint32_t cols, const float *y, const float *g, float *out);
bool metal_layernorm(uint32_t rows, uint32_t cols, const float *x, float *out);
bool metal_layernorm_backward_acc(uint32_t rows, uint32_t cols, const float *x, const float *y, const float *g, float *out);
bool metal_rmsnorm(uint32_t rows, uint32_t cols, float epsilon, const float *x, float *out);
bool metal_rmsnorm_backward_acc(uint32_t rows, uint32_t cols, float epsilon, const float *x, const float *y, const float *g, float *out);
bool metal_cross_entropy(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float *loss);
bool metal_cross_entropy_backward_acc(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, const float *g, float *out);

// metal_add adds scale * b, so that it can subtract too, and metal_fill sets
// every value. These are so simple that they're only worth sending in a batch.
bool metal_add(uint32_t n, const float *a, float scale, uint32_t nb, const float *b, float *out);
bool metal_mul(uint32_t n, const float *a, uint32_t nb, const float *b, float *out);
bool metal_mul_acc(uint32_t n, const float *g, uint32_t nb, const float *b, float *out);
bool metal_axpy_acc(uint32_t n, float scale, const float *g, float *out);
bool metal_reduce_acc(uint32_t n, float scale, const float *g, uint32_t nb, float *out);
bool metal_mul_reduce_acc(uint32_t n, const float *g, const float *a, uint32_t nb, float *out);
bool metal_relu(uint32_t n, const float *a, float *out);
bool metal_relu_backward_acc(uint32_t n, const float *x, const float *g, float *out);
bool metal_gelu(uint32_t n, const float *a, float *out);
bool metal_gelu_backward_acc(uint32_t n, const float *x, const float *g, float *out);
bool metal_silu(uint32_t n, const float *a, float *out);
bool metal_silu_backward_acc(uint32_t n, const float *x, const float *g, float *out);
bool metal_rotate(uint32_t n, const float *a, uint32_t nt, const float *turns, float *out);
bool metal_rotate_backward_acc(uint32_t n, const float *g, uint32_t nt, const float *turns, float *out);
bool metal_transpose(uint32_t outer, uint32_t a, uint32_t middle, uint32_t b, uint32_t inner, const void *x, void *out, bool acc);
bool metal_fill(uint32_t n, float value, float *out);

// Start a batch: until metal_end, the kernels above don't wait for the result.
// They're sent together, and run in order. Returns false if there's no GPU to
// use. Each thread has a batch of its own.
bool metal_begin(void);

// Returns true between metal_begin and metal_end
bool metal_batching(void);

// How many kernels this thread has sent to the GPU. The results can be exactly the
// same as the CPU's, so the tests use this to check which one did the work.
uint64_t metal_sent(void);

// Wait for everything in the batch so far. The CPU has to do this before it reads
// or writes memory which the GPU may be using. Does nothing without a batch.
void metal_wait(void);

// Wait for the batch, and finish it
void metal_end(void);

#else

static inline bool metal_enable(uint32_t operations)
{
    (void)operations;
    return false;
}

static inline void *metal_alloc(size_t size)
{
    (void)size;
    return NULL;
}

static inline bool metal_free(void *mem)
{
    (void)mem;
    return false;
}

static inline bool metal_has(const void *mem, size_t size)
{
    (void)mem, (void)size;
    return false;
}

// The kernels are never there to call
#define metal_matmul(...) false
#define metal_matmul_packed(...) false
#define metal_softmax(...) false
#define metal_softmax_backward_acc(...) false
#define metal_layernorm(...) false
#define metal_layernorm_backward_acc(...) false
#define metal_rmsnorm(...) false
#define metal_rmsnorm_backward_acc(...) false
#define metal_cross_entropy(...) false
#define metal_cross_entropy_backward_acc(...) false
#define metal_add(...) false
#define metal_mul(...) false
#define metal_mul_acc(...) false
#define metal_axpy_acc(...) false
#define metal_reduce_acc(...) false
#define metal_mul_reduce_acc(...) false
#define metal_relu(...) false
#define metal_relu_backward_acc(...) false
#define metal_gelu(...) false
#define metal_gelu_backward_acc(...) false
#define metal_silu(...) false
#define metal_silu_backward_acc(...) false
#define metal_rotate(...) false
#define metal_rotate_backward_acc(...) false
#define metal_transpose(...) false
#define metal_fill(...) false

static inline bool metal_begin(void)
{
    return false;
}

static inline bool metal_batching(void)
{
    return false;
}

static inline void metal_wait(void)
{
}

static inline void metal_end(void)
{
}

#endif

#endif
