#include <stdlib.h>
#include <string.h>
#include "tensor_private.h"
#include "kernel/metal/kernels.h"

///////////////////////////////////////////////////////////////////////////////

// Allocations are aligned to 8 bytes
#define TENSOR_POOL_ALIGN 8

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

tensor_pool_t *tensor_pool_create(size_t memsize)
{
    assert(memsize);

    tensor_pool_t *pool = malloc(sizeof(tensor_pool_t));
    if (pool == NULL)
    {
        return NULL;
    }
    // Memory which the GPU can use too. Without CTENSOR_METAL, metal_alloc does
    // nothing and returns NULL: see kernel/metal/kernels.h
    pool->mem = metal_alloc(memsize);
    if (pool->mem == NULL)
    {
        pool->mem = malloc(memsize);
    }
    if (pool->mem == NULL)
    {
        free(pool);
        return NULL;
    }
    pool->memsize = memsize;
    pool->memused = 0;
    pool->nallocs = 0;
    pool->mempeak = 0;
    pool->nograd = false;
    pool->lazy = 0;
    pool->first = pool->last = NULL;
    return pool;
}

void tensor_pool_zero(tensor_pool_t *pool)
{
    assert(pool);
    pool->memused = 0;
    pool->nallocs = 0;
    pool->mempeak = 0;
    pool->first = pool->last = NULL;
}

void tensor_pool_destroy(tensor_pool_t *pool)
{
    if (pool)
    {
        if (!metal_free(pool->mem))
        {
            free(pool->mem);
        }
        free(pool);
    }
}

bool tensor_use_gpu(bool on)
{
    return tensor_use_gpu_for(on ? TENSOR_GPU_ALL : 0);
}

bool tensor_use_gpu_for(uint32_t operations)
{
    return metal_enable(operations);
}

bool tensor_pool_gpu(tensor_pool_t *pool)
{
    assert(pool);
    return metal_has(pool->mem, pool->memsize);
}

void *tensor_pool_alloc(tensor_pool_t *pool, size_t size, uint32_t *id)
{
    // Zeroed, so gradients start at zero
    void *ptr = tensor_pool_alloc_dirty(pool, size, id);
    return ptr ? memset(ptr, 0, size) : NULL;
}

void *tensor_pool_alloc_dirty(tensor_pool_t *pool, size_t size, uint32_t *id)
{
    assert(pool);
    assert(size);

    // Round the size up to the alignment
    size = (size + TENSOR_POOL_ALIGN - 1) & ~(size_t)(TENSOR_POOL_ALIGN - 1);
    if (pool->memused + size > pool->memsize)
    {
        debug("tensor_pool_alloc: memory exhausted, size=%zu, used=%zu, total=%zu\n", size, pool->memused, pool->memsize);
        return NULL;
    }
    void *ptr = pool->mem + pool->memused;
    pool->memused += size;
    pool->mempeak = pool->memused > pool->mempeak ? pool->memused : pool->mempeak;

    if (id != NULL)
    {
        *id = ++pool->nallocs;
    }
    return ptr;
}

size_t tensor_pool_size(tensor_pool_t *pool)
{
    assert(pool);
    return pool->memsize;
}

size_t tensor_pool_used(tensor_pool_t *pool)
{
    assert(pool);
    return pool->memused;
}

size_t tensor_pool_peak(tensor_pool_t *pool)
{
    assert(pool);
    return pool->mempeak;
}

bool tensor_pool_use_grad(tensor_pool_t *pool, bool on)
{
    assert(pool);
    bool before = !pool->nograd;
    pool->nograd = !on;
    return before;
}

uint32_t tensor_pool_lazy(tensor_pool_t *pool, uint32_t flags)
{
    assert(pool);
    uint32_t before = pool->lazy;
    pool->lazy = flags;
    return before;
}

void tensor_pool_rewind(tensor_pool_t *pool, size_t used)
{
    assert(pool);
    assert(used <= pool->memused);
    pool->memused = used;

    // Take any tensors which were freed off the end of the list. They're in the
    // order they were allocated.
    const char *end = pool->mem + used;
    tensor_t *last = NULL;
    for (tensor_t *t = pool->first; t != NULL && (const char *)t < end; t = t->later)
    {
        last = t;
    }
    pool->last = last;
    if (last == NULL)
    {
        pool->first = NULL;
    }
    else
    {
        last->later = NULL;
    }
}
