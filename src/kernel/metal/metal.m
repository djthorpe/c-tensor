// Runs kernels on the GPU with Metal. It's written in Objective-C, as that's
// what Metal is called from.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>
#include "kernel/metal/kernels.h"
#include "kernels_metal.h" // kernels.metal as an array of bytes, made by CMake

// Must match kernels.metal
#define TILE 32
#define THREADS 512
#define TEAM 32

typedef struct
{
    uint32_t n, k, m;
    uint32_t ta, tb;
    uint32_t acc;
} matmul_args_t;

typedef struct
{
    uint32_t cols;
    float scale;
} rows_args_t;

typedef enum
{
    KERNEL_MATMUL,
    KERNEL_SOFTMAX,
    KERNEL_SOFTMAX_BACKWARD,
    KERNEL_CROSS_ENTROPY,
    KERNEL_CROSS_ENTROPY_BACKWARD,
    KERNEL_LAYERNORM,
    KERNEL_LAYERNORM_BACKWARD,
    KERNELS,
} metal_kernel_t;

// What each is called in kernels.metal, and the switch which turns it on
static const struct
{
    const char *name;
    uint32_t operation;
} about[KERNELS] = {
    [KERNEL_MATMUL] = {"matmul", TENSOR_GPU_MATMUL},
    [KERNEL_SOFTMAX] = {"softmax", TENSOR_GPU_SOFTMAX},
    [KERNEL_SOFTMAX_BACKWARD] = {"softmax_backward", TENSOR_GPU_SOFTMAX},
    [KERNEL_CROSS_ENTROPY] = {"cross_entropy", TENSOR_GPU_CROSS_ENTROPY},
    [KERNEL_CROSS_ENTROPY_BACKWARD] = {"cross_entropy_backward", TENSOR_GPU_CROSS_ENTROPY},
    [KERNEL_LAYERNORM] = {"layernorm", TENSOR_GPU_LAYERNORM},
    [KERNEL_LAYERNORM_BACKWARD] = {"layernorm_backward", TENSOR_GPU_LAYERNORM},
};

// Some memory for a kernel to use
typedef struct
{
    const void *mem;
    size_t size;
} metal_memory_t;

static atomic_uint enabled = TENSOR_GPU_ALL; // The operations to use the GPU for
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> kernels[KERNELS];
static bool ready; // Set once they're compiled, if this GPU can run them

// All the memory from metal_alloc. There's one for each pool, so only a few.
// Every pool shares the list, and pools can be used by different threads, so
// only use it while holding the lock.
static NSMutableArray<id<MTLBuffer>> *buffers;
static pthread_mutex_t buffers_lock = PTHREAD_MUTEX_INITIALIZER;

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// Find the GPU, the first time it's needed. Other threads wait until it's done.
static bool metal_device(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        device = MTLCreateSystemDefaultDevice();
        // Multiplying 8 x 8 blocks needs Apple's own GPUs: an M1 or later
        if (![device supportsFamily:MTLGPUFamilyApple7])
        {
            device = nil;
        }
        queue = [device newCommandQueue];
        buffers = [NSMutableArray array];
    });
    return device != nil && queue != nil;
}

// Compile the kernels, the first time they're needed
static bool metal_kernels(void)
{
    static dispatch_once_t once;
    if (!metal_device())
    {
        return false;
    }
    dispatch_once(&once, ^{
        NSError *error = nil;
        NSString *source = [[NSString alloc] initWithBytes:kernels_metal length:sizeof(kernels_metal) encoding:NSUTF8StringEncoding];
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        ready = true;
        for (int i = 0; i < KERNELS; i++)
        {
            id<MTLFunction> function = [library newFunctionWithName:@(about[i].name)];
            kernels[i] = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (kernels[i] == nil)
            {
                // A mistake in kernels.metal, not a problem with the computer
                fprintf(stderr, "metal: can't compile %s: %s\n", about[i].name, error.localizedDescription.UTF8String);
                abort();
            }
            NSUInteger threads = i == KERNEL_MATMUL ? THREADS : TEAM;
            ready = ready && kernels[i].threadExecutionWidth == TEAM && kernels[i].maxTotalThreadsPerThreadgroup >= threads;
        }
    });
    return ready;
}

// Find which buffer some memory is in, and how far from its start
static id<MTLBuffer> metal_buffer(const void *mem, size_t size, NSUInteger *offset)
{
    uintptr_t at = (uintptr_t)mem;
    id<MTLBuffer> found = nil;
    pthread_mutex_lock(&buffers_lock);
    for (id<MTLBuffer> buffer in buffers)
    {
        uintptr_t start = (uintptr_t)buffer.contents;
        if (at >= start && at - start < buffer.length && size <= buffer.length - (at - start))
        {
            *offset = at - start;
            found = buffer;
            break;
        }
    }
    pthread_mutex_unlock(&buffers_lock);
    return found;
}

// Run a kernel and wait for it. Its buffers are the memory, in order, and then
// the arguments. There are this many groups, of this many threads. Returns
// false, without running it, if it's turned off or the GPU can't use the memory.
static bool metal_run(metal_kernel_t kernel, int nmemory, const metal_memory_t *memory, const void *args, size_t size, MTLSize groups, NSUInteger threads)
{
    if (!(enabled & about[kernel].operation) || !metal_kernels())
    {
        return false;
    }

    // Write down what to do, send it to the GPU, and wait until it's done
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:kernels[kernel]];
    for (int i = 0; i < nmemory; i++)
    {
        NSUInteger offset;
        id<MTLBuffer> buffer = metal_buffer(memory[i].mem, memory[i].size, &offset);
        if (buffer == nil)
        {
            [encoder endEncoding];
            return false;
        }
        [encoder setBuffer:buffer offset:offset atIndex:(NSUInteger)i];
    }
    [encoder setBytes:args length:size atIndex:(NSUInteger)nmemory];
    if (kernel == KERNEL_MATMUL)
    {
        [encoder setThreadgroupMemoryLength:TILE * TILE * sizeof(float) atIndex:0];
        [encoder setThreadgroupMemoryLength:TILE * TILE * sizeof(float) atIndex:1];
    }
    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted)
    {
        // It may have written some of the result, so there's no going back
        fprintf(stderr, "metal: %s failed on the GPU: %s\n", about[kernel].name, commands.error.localizedDescription.UTF8String);
        abort();
    }
    return true;
}

// The same, for the kernels which have a team of threads for each row
static bool metal_run_rows(metal_kernel_t kernel, uint32_t rows, rows_args_t args, int nmemory, const metal_memory_t *memory)
{
    @autoreleasepool
    {
        return metal_run(kernel, nmemory, memory, &args, sizeof(args), MTLSizeMake(rows, 1, 1), TEAM);
    }
}

// How many labels there are, without those to ignore
static uint32_t metal_count_labels(uint32_t rows, const int32_t *labels)
{
    uint32_t count = 0;
    for (uint32_t i = 0; i < rows; i++)
    {
        count += labels[i] != TENSOR_IGNORE;
    }
    return count;
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

bool metal_enable(uint32_t operations)
{
    @autoreleasepool
    {
        enabled = operations & TENSOR_GPU_ALL;
        return enabled != 0 && metal_kernels();
    }
}

void *metal_alloc(size_t size)
{
    @autoreleasepool
    {
        // Asking for more than the largest buffer can be an error, not just nil
        if (!metal_device() || size > device.maxBufferLength)
        {
            return NULL;
        }
        id<MTLBuffer> buffer = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (buffer == nil)
        {
            return NULL;
        }
        pthread_mutex_lock(&buffers_lock);
        [buffers addObject:buffer];
        pthread_mutex_unlock(&buffers_lock);
        return buffer.contents;
    }
}

bool metal_free(void *mem)
{
    @autoreleasepool
    {
        bool found = false;
        pthread_mutex_lock(&buffers_lock);
        for (NSUInteger i = 0; i < buffers.count && !found; i++)
        {
            if (buffers[i].contents == mem)
            {
                [buffers removeObjectAtIndex:i];
                found = true;
            }
        }
        pthread_mutex_unlock(&buffers_lock);
        return found;
    }
}

bool metal_has(const void *mem, size_t size)
{
    @autoreleasepool
    {
        NSUInteger offset;
        return metal_kernels() && metal_buffer(mem, size, &offset) != nil;
    }
}

bool metal_matmul(uint32_t batch, uint32_t n, uint32_t k, uint32_t m,
                  const float *a, bool ta, const float *b, bool tb,
                  float *out, bool acc)
{
    @autoreleasepool
    {
        const metal_memory_t memory[] = {
            {a, (size_t)batch * n * k * sizeof(float)},
            {b, (size_t)batch * k * m * sizeof(float)},
            {out, (size_t)batch * n * m * sizeof(float)},
        };
        matmul_args_t args = {.n = n, .k = k, .m = m, .ta = ta, .tb = tb, .acc = acc};
        MTLSize tiles = MTLSizeMake(((NSUInteger)m + TILE - 1) / TILE, ((NSUInteger)n + TILE - 1) / TILE, batch);
        return metal_run(KERNEL_MATMUL, 3, memory, &args, sizeof(args), tiles, THREADS);
    }
}

bool metal_softmax(uint32_t rows, uint32_t cols, const float *a, float *out)
{
    size_t size = (size_t)rows * cols * sizeof(float);
    return metal_run_rows(KERNEL_SOFTMAX, rows, (rows_args_t){cols, 0}, 2, (metal_memory_t[]){{a, size}, {out, size}});
}

bool metal_softmax_backward_acc(uint32_t rows, uint32_t cols, const float *y, const float *g, float *out)
{
    size_t size = (size_t)rows * cols * sizeof(float);
    return metal_run_rows(KERNEL_SOFTMAX_BACKWARD, rows, (rows_args_t){cols, 0}, 3, (metal_memory_t[]){{y, size}, {g, size}, {out, size}});
}

bool metal_cross_entropy(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float *loss)
{
    // Somewhere for the GPU to put the loss for each row
    float *losses = enabled & TENSOR_GPU_CROSS_ENTROPY ? metal_alloc(rows * sizeof(float)) : NULL;
    if (losses == NULL)
    {
        return false;
    }
    const metal_memory_t memory[] = {{logits, (size_t)rows * cols * sizeof(float)}, {labels, rows * sizeof(int32_t)}, {losses, rows * sizeof(float)}};
    bool ok = metal_run_rows(KERNEL_CROSS_ENTROPY, rows, (rows_args_t){cols, 0}, 3, memory);
    if (ok)
    {
        double sum = 0;
        for (uint32_t i = 0; i < rows; i++)
        {
            sum += losses[i];
        }
        uint32_t count = metal_count_labels(rows, labels);
        *loss = count > 0 ? (float)(sum / count) : 0;
    }
    metal_free(losses);
    return ok;
}

bool metal_cross_entropy_backward_acc(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float g, float *out)
{
    uint32_t count = metal_count_labels(rows, labels);
    size_t size = (size_t)rows * cols * sizeof(float);
    return count > 0 && metal_run_rows(KERNEL_CROSS_ENTROPY_BACKWARD, rows, (rows_args_t){cols, g / count}, 3, (metal_memory_t[]){{logits, size}, {labels, rows * sizeof(int32_t)}, {out, size}});
}

bool metal_layernorm(uint32_t rows, uint32_t cols, const float *x, float *out)
{
    size_t size = (size_t)rows * cols * sizeof(float);
    return metal_run_rows(KERNEL_LAYERNORM, rows, (rows_args_t){cols, 0}, 2, (metal_memory_t[]){{x, size}, {out, size}});
}

bool metal_layernorm_backward_acc(uint32_t rows, uint32_t cols, const float *x, const float *y, const float *g, float *out)
{
    size_t size = (size_t)rows * cols * sizeof(float);
    return metal_run_rows(KERNEL_LAYERNORM_BACKWARD, rows, (rows_args_t){cols, 0}, 4, (metal_memory_t[]){{x, size}, {y, size}, {g, size}, {out, size}});
}
