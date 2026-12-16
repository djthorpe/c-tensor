// Runs kernels on the GPU with Metal. It's written in Objective-C, as that's
// what Metal is called from.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include "kernel/metal/kernels.h"
#include "kernels_metal.h" // kernels.metal as an array of bytes, made by CMake

// Must match kernels.metal
#define TILE 32
#define THREADS 512

typedef struct
{
    uint32_t n, k, m;
    uint32_t ta, tb;
    uint32_t acc;
} matmul_args_t;

static atomic_bool enabled = true;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> matmul;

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
        id<MTLFunction> function = [library newFunctionWithName:@"matmul"];
        matmul = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        if (matmul == nil)
        {
            // A mistake in kernels.metal, not a problem with the computer
            fprintf(stderr, "metal: can't compile the kernels: %s\n", error.localizedDescription.UTF8String);
            abort();
        }
        else if (matmul.threadExecutionWidth != 32 || matmul.maxTotalThreadsPerThreadgroup < THREADS)
        {
            matmul = nil;
        }
    });
    return matmul != nil;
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

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

bool metal_enable(bool on)
{
    @autoreleasepool
    {
        enabled = on;
        return on && metal_kernels();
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
        if (!enabled || !metal_kernels())
        {
            return false;
        }
        NSUInteger at_a, at_b, at_out;
        id<MTLBuffer> buffer_a = metal_buffer(a, (size_t)batch * n * k * sizeof(float), &at_a);
        id<MTLBuffer> buffer_b = metal_buffer(b, (size_t)batch * k * m * sizeof(float), &at_b);
        id<MTLBuffer> buffer_out = metal_buffer(out, (size_t)batch * n * m * sizeof(float), &at_out);
        if (buffer_a == nil || buffer_b == nil || buffer_out == nil)
        {
            return false;
        }

        // Write down what to do, send it to the GPU, and wait until it's done
        matmul_args_t args = {.n = n, .k = k, .m = m, .ta = ta, .tb = tb, .acc = acc};
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:matmul];
        [encoder setBuffer:buffer_a offset:at_a atIndex:0];
        [encoder setBuffer:buffer_b offset:at_b atIndex:1];
        [encoder setBuffer:buffer_out offset:at_out atIndex:2];
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        [encoder setThreadgroupMemoryLength:TILE * TILE * sizeof(float) atIndex:0];
        [encoder setThreadgroupMemoryLength:TILE * TILE * sizeof(float) atIndex:1];
        MTLSize tiles = MTLSizeMake(((NSUInteger)m + TILE - 1) / TILE, ((NSUInteger)n + TILE - 1) / TILE, batch);
        [encoder dispatchThreadgroups:tiles threadsPerThreadgroup:MTLSizeMake(THREADS, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted)
        {
            // It may have written some of the result, so there's no going back
            fprintf(stderr, "metal: the GPU failed: %s\n", commands.error.localizedDescription.UTF8String);
            abort();
        }
        return true;
    }
}
