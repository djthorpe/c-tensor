#ifndef TENSOR_PRIVATE_METAL_KERNELS_H
#define TENSOR_PRIVATE_METAL_KERNELS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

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
// result. Returns false, without changing out, if the GPU can't be used: it's
// turned off, or the memory isn't from metal_alloc.
bool metal_matmul(uint32_t batch, uint32_t n, uint32_t k, uint32_t m,
                  const float *a, bool ta, const float *b, bool tb,
                  float *out, bool acc);

// As the cpu_ functions with the same names. Like metal_matmul, they wait for the
// result, and return false without changing anything if the GPU can't be used.
bool metal_softmax(uint32_t rows, uint32_t cols, const float *a, float *out);
bool metal_softmax_backward_acc(uint32_t rows, uint32_t cols, const float *y, const float *g, float *out);
bool metal_layernorm(uint32_t rows, uint32_t cols, const float *x, float *out);
bool metal_layernorm_backward_acc(uint32_t rows, uint32_t cols, const float *x, const float *y, const float *g, float *out);
bool metal_cross_entropy(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float *loss);
bool metal_cross_entropy_backward_acc(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float g, float *out);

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

static inline bool metal_matmul(uint32_t batch, uint32_t n, uint32_t k, uint32_t m,
                                const float *a, bool ta, const float *b, bool tb,
                                float *out, bool acc)
{
    (void)batch, (void)n, (void)k, (void)m, (void)a, (void)ta, (void)b, (void)tb, (void)out, (void)acc;
    return false;
}

static inline bool metal_softmax(uint32_t rows, uint32_t cols, const float *a, float *out)
{
    (void)rows, (void)cols, (void)a, (void)out;
    return false;
}

static inline bool metal_softmax_backward_acc(uint32_t rows, uint32_t cols, const float *y, const float *g, float *out)
{
    (void)rows, (void)cols, (void)y, (void)g, (void)out;
    return false;
}

static inline bool metal_layernorm(uint32_t rows, uint32_t cols, const float *x, float *out)
{
    (void)rows, (void)cols, (void)x, (void)out;
    return false;
}

static inline bool metal_layernorm_backward_acc(uint32_t rows, uint32_t cols, const float *x, const float *y, const float *g, float *out)
{
    (void)rows, (void)cols, (void)x, (void)y, (void)g, (void)out;
    return false;
}

static inline bool metal_cross_entropy(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float *loss)
{
    (void)rows, (void)cols, (void)logits, (void)labels, (void)loss;
    return false;
}

static inline bool metal_cross_entropy_backward_acc(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float g, float *out)
{
    (void)rows, (void)cols, (void)logits, (void)labels, (void)g, (void)out;
    return false;
}

#endif

#endif
