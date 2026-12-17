// Runs kernels on the GPU with Metal. It's written in Objective-C, as that's
// what Metal is called from.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <tensor/tensor.h>
#include "kernel/cpu/kernels.h"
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

typedef struct
{
    uint32_t rows, cols;
    float scale;
} reduce_args_t;

typedef struct
{
    uint32_t a, middle, b, inner;
    uint32_t acc;
} transpose_args_t;

typedef enum
{
    KERNEL_MATMUL,
    KERNEL_MATMUL_FLOAT16,
    KERNEL_MATMUL_Q8,
    KERNEL_MATMUL_Q4,
    KERNEL_SOFTMAX,
    KERNEL_SOFTMAX_BACKWARD,
    KERNEL_CROSS_ENTROPY,
    KERNEL_CROSS_ENTROPY_BACKWARD,
    KERNEL_LAYERNORM,
    KERNEL_LAYERNORM_BACKWARD,
    KERNEL_RMSNORM,
    KERNEL_RMSNORM_BACKWARD,
    KERNEL_MEAN_LOSS,
    KERNEL_REDUCE_ACC,
    KERNEL_MULTIPLY_REDUCE_ACC,
    KERNEL_ADD,
    KERNEL_ADD_ACC,
    KERNEL_MULTIPLY,
    KERNEL_MULTIPLY_ACC,
    KERNEL_RELU,
    KERNEL_RELU_BACKWARD,
    KERNEL_GELU,
    KERNEL_GELU_BACKWARD,
    KERNEL_SILU,
    KERNEL_SILU_BACKWARD,
    KERNEL_ROTATE,
    KERNEL_ROTATE_BACKWARD,
    KERNEL_FILL,
    KERNEL_TRANSPOSE,
    KERNELS,
} metal_kernel_t;

// What each is called in kernels.metal, and the switch which turns it on
static const struct
{
    const char *name;
    uint32_t operation;
} about[KERNELS] = {
    [KERNEL_MATMUL] = {"matmul", TENSOR_GPU_MATMUL},
    [KERNEL_MATMUL_FLOAT16] = {"matmul", TENSOR_GPU_MATMUL},
    [KERNEL_MATMUL_Q8] = {"matmul", TENSOR_GPU_MATMUL},
    [KERNEL_MATMUL_Q4] = {"matmul", TENSOR_GPU_MATMUL},
    [KERNEL_SOFTMAX] = {"softmax", TENSOR_GPU_SOFTMAX},
    [KERNEL_SOFTMAX_BACKWARD] = {"softmax_backward", TENSOR_GPU_SOFTMAX},
    [KERNEL_CROSS_ENTROPY] = {"cross_entropy", TENSOR_GPU_CROSS_ENTROPY},
    [KERNEL_CROSS_ENTROPY_BACKWARD] = {"cross_entropy_backward", TENSOR_GPU_CROSS_ENTROPY},
    [KERNEL_LAYERNORM] = {"layernorm", TENSOR_GPU_LAYERNORM},
    [KERNEL_LAYERNORM_BACKWARD] = {"layernorm_backward", TENSOR_GPU_LAYERNORM},
    [KERNEL_RMSNORM] = {"rmsnorm", TENSOR_GPU_LAYERNORM},
    [KERNEL_RMSNORM_BACKWARD] = {"rmsnorm_backward", TENSOR_GPU_LAYERNORM},
    [KERNEL_MEAN_LOSS] = {"mean_loss", TENSOR_GPU_CROSS_ENTROPY},
    [KERNEL_REDUCE_ACC] = {"reduce_acc", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_MULTIPLY_REDUCE_ACC] = {"multiply_reduce_acc", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_ADD] = {"add", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_ADD_ACC] = {"add_acc", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_MULTIPLY] = {"multiply", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_MULTIPLY_ACC] = {"multiply_acc", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_RELU] = {"relu", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_RELU_BACKWARD] = {"relu_backward", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_GELU] = {"gelu", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_GELU_BACKWARD] = {"gelu_backward", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_SILU] = {"silu", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_SILU_BACKWARD] = {"silu_backward", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_ROTATE] = {"rotate_pairs", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_ROTATE_BACKWARD] = {"rotate_pairs_backward", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_FILL] = {"fill", TENSOR_GPU_ELEMENTWISE},
    [KERNEL_TRANSPOSE] = {"transpose", TENSOR_GPU_TRANSPOSE},
};

// The type of the second matrix, for the kernels which multiply. It's built into
// each when it's compiled, so it doesn't have to be checked for every number.
static const uint32_t types[KERNELS] = {
    [KERNEL_MATMUL] = TENSOR_FLOAT32,
    [KERNEL_MATMUL_FLOAT16] = TENSOR_FLOAT16,
    [KERNEL_MATMUL_Q8] = TENSOR_Q8,
    [KERNEL_MATMUL_Q4] = TENSOR_Q4,
};

// Some memory for a kernel to use
typedef struct
{
    const void *mem;
    size_t size;
} metal_memory_t;

#define METAL_MEMORY_MAX 4 // Most memory a kernel uses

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

// The batch which this thread is putting together. The first two are NULL until
// something is added to it. Objective-C doesn't look after objects which belong
// to a thread, so they're kept as plain pointers, and released by metal_wait.
static _Thread_local struct
{
    void *commands, *encoder;
    bool open;
} batch;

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
            MTLFunctionConstantValues *type = [[MTLFunctionConstantValues alloc] init];
            [type setConstantValue:&types[i] type:MTLDataTypeUInt atIndex:0];
            id<MTLFunction> function = [library newFunctionWithName:@(about[i].name) constantValues:type error:&error];
            kernels[i] = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (kernels[i] == nil)
            {
                // A mistake in kernels.metal, not a problem with the computer
                fprintf(stderr, "metal: can't compile %s: %s\n", about[i].name, error.localizedDescription.UTF8String);
                abort();
            }
            NSUInteger threads = i <= KERNEL_MATMUL_Q4 ? THREADS : TEAM;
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

// Wait until the GPU has finished some commands
static void metal_finish(id<MTLCommandBuffer> commands, const char *what)
{
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted)
    {
        // It may have written some of the result, so there's no going back
        fprintf(stderr, "metal: %s failed on the GPU: %s\n", what, commands.error.localizedDescription.UTF8String);
        abort();
    }
}

static _Thread_local uint64_t sent;

uint64_t metal_sent(void)
{
    return sent;
}

// Run a kernel, and wait for it unless there's a batch. Its buffers are the
// memory, in order, and then the arguments. There are this many groups, of this
// many threads. Returns false, without running it, if it's turned off or the GPU
// can't use the memory.
static bool metal_run(metal_kernel_t kernel, int nmemory, const metal_memory_t *memory, const void *args, size_t size, MTLSize groups, NSUInteger threads)
{
    if (!(enabled & about[kernel].operation) || !metal_kernels())
    {
        return false;
    }
    id<MTLBuffer> found[METAL_MEMORY_MAX];
    NSUInteger offsets[METAL_MEMORY_MAX];
    for (int i = 0; i < nmemory; i++)
    {
        found[i] = metal_buffer(memory[i].mem, memory[i].size, &offsets[i]);
        if (found[i] == nil)
        {
            return false;
        }
    }

    sent++;

    // Write down what to do. The kernels in an encoder run one after another.
    id<MTLCommandBuffer> commands = nil;
    id<MTLComputeCommandEncoder> encoder;
    if (batch.encoder != NULL)
    {
        encoder = (__bridge id<MTLComputeCommandEncoder>)batch.encoder;
    }
    else
    {
        commands = [queue commandBuffer];
        encoder = [commands computeCommandEncoder];
        if (batch.open)
        {
            batch.commands = (void *)CFBridgingRetain(commands);
            batch.encoder = (void *)CFBridgingRetain(encoder);
        }
    }
    [encoder setComputePipelineState:kernels[kernel]];
    for (int i = 0; i < nmemory; i++)
    {
        [encoder setBuffer:found[i] offset:offsets[i] atIndex:(NSUInteger)i];
    }
    [encoder setBytes:args length:size atIndex:(NSUInteger)nmemory];
    if (kernel <= KERNEL_MATMUL_Q4)
    {
        [encoder setThreadgroupMemoryLength:TILE * TILE * sizeof(float) atIndex:0];
        [encoder setThreadgroupMemoryLength:TILE * TILE * sizeof(float) atIndex:1];
    }
    if (threads == 1)
    {
        // Threads on their own can be put in groups of any size
        [encoder dispatchThreads:groups threadsPerThreadgroup:MTLSizeMake(kernels[kernel].maxTotalThreadsPerThreadgroup, 1, 1)];
    }
    else
    {
        [encoder dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    // Send it to the GPU, and wait until it's done
    if (!batch.open)
    {
        [encoder endEncoding];
        metal_finish(commands, about[kernel].name);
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

// The same, for the kernels which have one thread for each value
static bool metal_run_values(metal_kernel_t kernel, uint32_t n, const void *args, size_t size, int nmemory, const metal_memory_t *memory)
{
    @autoreleasepool
    {
        return metal_run(kernel, nmemory, memory, args, size, MTLSizeMake(n, 1, 1), 1);
    }
}

// The same, for the kernels which have a team of threads for each column
static bool metal_run_columns(metal_kernel_t kernel, reduce_args_t args, int nmemory, const metal_memory_t *memory)
{
    @autoreleasepool
    {
        return metal_run(kernel, nmemory, memory, &args, sizeof(args), MTLSizeMake(args.cols, 1, 1), TEAM);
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

bool metal_matmul_packed(uint32_t n, uint32_t k, uint32_t m, const float *a, tensor_dtype_t dtype, const void *b, bool tb, float *out)
{
    @autoreleasepool
    {
        const metal_memory_t memory[] = {
            {a, (size_t)n * k * sizeof(float)},
            {b, cpu_packed_size(dtype, (size_t)k * m)},
            {out, (size_t)n * m * sizeof(float)},
        };
        metal_kernel_t kernel = dtype == TENSOR_FLOAT16 ? KERNEL_MATMUL_FLOAT16 : dtype == TENSOR_Q8 ? KERNEL_MATMUL_Q8 : KERNEL_MATMUL_Q4;
        matmul_args_t args = {.n = n, .k = k, .m = m, .tb = tb};
        MTLSize tiles = MTLSizeMake(((NSUInteger)m + TILE - 1) / TILE, ((NSUInteger)n + TILE - 1) / TILE, 1);
        return metal_run(kernel, 3, memory, &args, sizeof(args), tiles, THREADS);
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
    // Somewhere for the GPU to put the loss for each row. It can be freed before
    // the batch is done, as the batch holds on to it too.
    float *losses = enabled & TENSOR_GPU_CROSS_ENTROPY && metal_has(loss, sizeof(float)) ? metal_alloc(rows * sizeof(float)) : NULL;
    if (losses == NULL)
    {
        return false;
    }
    uint32_t count = metal_count_labels(rows, labels);
    const metal_memory_t memory[] = {{logits, (size_t)rows * cols * sizeof(float)}, {labels, rows * sizeof(int32_t)}, {losses, rows * sizeof(float)}};

    // Two kernels, so without a batch, make one to only wait once
    bool alone = !batch.open;
    batch.open = true;
    bool ok = metal_run_rows(KERNEL_CROSS_ENTROPY, rows, (rows_args_t){cols, 0}, 3, memory) &&
              metal_run_rows(KERNEL_MEAN_LOSS, 1, (rows_args_t){rows, count > 0 ? 1.0f / count : 0}, 2, (metal_memory_t[]){{losses, rows * sizeof(float)}, {loss, sizeof(float)}});
    if (alone)
    {
        metal_end();
    }
    metal_free(losses);
    return ok;
}

bool metal_cross_entropy_backward_acc(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, const float *g, float *out)
{
    uint32_t count = metal_count_labels(rows, labels);
    size_t size = (size_t)rows * cols * sizeof(float);
    return count > 0 && metal_run_rows(KERNEL_CROSS_ENTROPY_BACKWARD, rows, (rows_args_t){cols, 1.0f / count}, 4, (metal_memory_t[]){{logits, size}, {labels, rows * sizeof(int32_t)}, {g, sizeof(float)}, {out, size}});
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

bool metal_rmsnorm(uint32_t rows, uint32_t cols, float epsilon, const float *x, float *out)
{
    size_t size = (size_t)rows * cols * sizeof(float);
    return metal_run_rows(KERNEL_RMSNORM, rows, (rows_args_t){cols, epsilon}, 2, (metal_memory_t[]){{x, size}, {out, size}});
}

bool metal_rmsnorm_backward_acc(uint32_t rows, uint32_t cols, float epsilon, const float *x, const float *y, const float *g, float *out)
{
    size_t size = (size_t)rows * cols * sizeof(float);
    return metal_run_rows(KERNEL_RMSNORM_BACKWARD, rows, (rows_args_t){cols, epsilon}, 4, (metal_memory_t[]){{x, size}, {y, size}, {g, size}, {out, size}});
}

bool metal_add(uint32_t n, const float *a, float scale, uint32_t nb, const float *b, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_ADD, n, &(rows_args_t){nb, scale}, sizeof(rows_args_t), 3, (metal_memory_t[]){{a, size}, {b, nb * sizeof(float)}, {out, size}});
}

bool metal_mul(uint32_t n, const float *a, uint32_t nb, const float *b, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_MULTIPLY, n, &(rows_args_t){nb, 0}, sizeof(rows_args_t), 3, (metal_memory_t[]){{a, size}, {b, nb * sizeof(float)}, {out, size}});
}

bool metal_mul_acc(uint32_t n, const float *g, uint32_t nb, const float *b, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_MULTIPLY_ACC, n, &(rows_args_t){nb, 0}, sizeof(rows_args_t), 3, (metal_memory_t[]){{g, size}, {b, nb * sizeof(float)}, {out, size}});
}

bool metal_axpy_acc(uint32_t n, float scale, const float *g, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_ADD_ACC, n, &(rows_args_t){n, scale}, sizeof(rows_args_t), 2, (metal_memory_t[]){{g, size}, {out, size}});
}

bool metal_reduce_acc(uint32_t n, float scale, const float *g, uint32_t nb, float *out)
{
    return metal_run_columns(KERNEL_REDUCE_ACC, (reduce_args_t){n / nb, nb, scale}, 2, (metal_memory_t[]){{g, n * sizeof(float)}, {out, nb * sizeof(float)}});
}

bool metal_mul_reduce_acc(uint32_t n, const float *g, const float *a, uint32_t nb, float *out)
{
    if (nb == n)
    {
        return metal_mul_acc(n, g, n, a, out); // Nothing to add up
    }
    return metal_run_columns(KERNEL_MULTIPLY_REDUCE_ACC, (reduce_args_t){n / nb, nb, 1}, 3, (metal_memory_t[]){{g, n * sizeof(float)}, {a, n * sizeof(float)}, {out, nb * sizeof(float)}});
}

bool metal_relu(uint32_t n, const float *a, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_RELU, n, &(rows_args_t){n, 0}, sizeof(rows_args_t), 2, (metal_memory_t[]){{a, size}, {out, size}});
}

bool metal_relu_backward_acc(uint32_t n, const float *x, const float *g, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_RELU_BACKWARD, n, &(rows_args_t){n, 0}, sizeof(rows_args_t), 3, (metal_memory_t[]){{x, size}, {g, size}, {out, size}});
}

bool metal_gelu(uint32_t n, const float *a, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_GELU, n, &(rows_args_t){n, 0}, sizeof(rows_args_t), 2, (metal_memory_t[]){{a, size}, {out, size}});
}

bool metal_gelu_backward_acc(uint32_t n, const float *x, const float *g, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_GELU_BACKWARD, n, &(rows_args_t){n, 0}, sizeof(rows_args_t), 3, (metal_memory_t[]){{x, size}, {g, size}, {out, size}});
}

bool metal_silu(uint32_t n, const float *a, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_SILU, n, &(rows_args_t){n, 0}, sizeof(rows_args_t), 2, (metal_memory_t[]){{a, size}, {out, size}});
}

bool metal_silu_backward_acc(uint32_t n, const float *x, const float *g, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_SILU_BACKWARD, n, &(rows_args_t){n, 0}, sizeof(rows_args_t), 3, (metal_memory_t[]){{x, size}, {g, size}, {out, size}});
}

bool metal_rotate(uint32_t n, const float *a, uint32_t nt, const float *turns, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_ROTATE, n, &(rows_args_t){nt, 0}, sizeof(rows_args_t), 3, (metal_memory_t[]){{a, size}, {turns, nt * sizeof(float)}, {out, size}});
}

bool metal_rotate_backward_acc(uint32_t n, const float *g, uint32_t nt, const float *turns, float *out)
{
    size_t size = n * sizeof(float);
    return metal_run_values(KERNEL_ROTATE_BACKWARD, n, &(rows_args_t){nt, 0}, sizeof(rows_args_t), 3, (metal_memory_t[]){{g, size}, {turns, nt * sizeof(float)}, {out, size}});
}

bool metal_transpose(uint32_t outer, uint32_t a, uint32_t middle, uint32_t b, uint32_t inner, const void *x, void *out, bool acc)
{
    uint32_t n = outer * a * middle * b * inner;
    transpose_args_t args = {.a = a, .middle = middle, .b = b, .inner = inner, .acc = acc};
    return metal_run_values(KERNEL_TRANSPOSE, n, &args, sizeof(args), 2, (metal_memory_t[]){{x, n * sizeof(float)}, {out, n * sizeof(float)}});
}

bool metal_fill(uint32_t n, float value, float *out)
{
    return metal_run_values(KERNEL_FILL, n, &(rows_args_t){n, value}, sizeof(rows_args_t), 1, (metal_memory_t[]){{out, n * sizeof(float)}});
}

bool metal_begin(void)
{
    @autoreleasepool
    {
        batch.open = enabled != 0 && metal_kernels();
        return batch.open;
    }
}

bool metal_batching(void)
{
    return batch.open;
}

void metal_wait(void)
{
    if (batch.encoder == NULL)
    {
        return;
    }
    @autoreleasepool
    {
        // From here, they're released like any other object
        id<MTLComputeCommandEncoder> encoder = CFBridgingRelease(batch.encoder);
        id<MTLCommandBuffer> commands = CFBridgingRelease(batch.commands);
        batch.encoder = batch.commands = NULL;
        [encoder endEncoding];
        metal_finish(commands, "a batch");
    }
}

void metal_end(void)
{
    metal_wait();
    batch.open = false;
}
