#ifndef TENSOR_PRIVATE_POOL_H
#define TENSOR_PRIVATE_POOL_H

struct tensor_pool_instance
{
    size_t memsize;
    size_t memused;
    char *mem;

    // The number of allocations, used to give each one a unique id
    uint32_t nallocs;
};

#endif
