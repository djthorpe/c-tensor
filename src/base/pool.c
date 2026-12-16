#include <stdlib.h>
#include <string.h>
#include "tensor_private.h"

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
    pool->mem = malloc(memsize);
    if (pool->mem == NULL)
    {
        free(pool);
        return NULL;
    }
    pool->memsize = memsize;
    pool->memused = 0;
    pool->nallocs = 0;
    return pool;
}

void tensor_pool_zero(tensor_pool_t *pool)
{
    assert(pool);
    pool->memused = 0;
    pool->nallocs = 0;
}

void tensor_pool_destroy(tensor_pool_t *pool)
{
    if (pool)
    {
        free(pool->mem);
        free(pool);
    }
}

void *tensor_pool_alloc(tensor_pool_t *pool, size_t size, uint32_t *id)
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

    if (id != NULL)
    {
        *id = ++pool->nallocs;
    }

    // Zeroed, so gradients start at zero
    return memset(ptr, 0, size);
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

void tensor_pool_rewind(tensor_pool_t *pool, size_t used)
{
    assert(pool);
    assert(used <= pool->memused);
    pool->memused = used;
}
