#ifndef TENSOR_PRIVATE_POOL_H
#define TENSOR_PRIVATE_POOL_H

#include <tensor/tensor.h>

struct tensor_pool_instance
{
    size_t memsize;
    size_t memused;
    char *mem;

    // The number of allocations, used to give each one a unique id
    uint32_t nallocs;

    // The most memory used since the pool was created or zeroed
    size_t mempeak;

    // Set if the results of operations don't get gradients
    bool nograd;

    // TENSOR_LAZY_* flags, or zero to run operations straight away, and the
    // list of those waiting to run
    uint32_t lazy;
    tensor_t *first, *last;
};

// As tensor_pool_alloc, but whatever was in the memory before is still there
void *tensor_pool_alloc_dirty(tensor_pool_t *pool, size_t size, uint32_t *id);

#endif
