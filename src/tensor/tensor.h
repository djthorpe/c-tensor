#ifndef TENSOR_PRIVATE_TENSOR_H
#define TENSOR_PRIVATE_TENSOR_H

// The operation which produced a tensor
typedef enum
{
    OP_NONE = 0, // Created directly: an input or a parameter
    OP_VIEW,     // Shares the values and gradients of a
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_MATMUL,
    OP_TANH,
    OP_SIGMOID,
    OP_RELU,
    OP_SUM,
    OP_MEAN,
    OP_MSE,
    OP_SOFTMAX,
    OP_CROSS_ENTROPY,
    OP_UNFOLD,
    OP_MAXPOOL2D,
    OP_TRANSPOSE,
    OP_LAYERNORM,
    OP_GATHER,
} tensor_op_t;

struct tensor_instance
{
    uint32_t id;
    tensor_pool_t *pool;
    tensor_dtype_t dtype;

    // Shape: dims[0..ndims-1], with nelems = product of dims. A scalar has
    // ndims = 0 and nelems = 1. Values are stored row-major: the last
    // dimension varies fastest.
    uint8_t ndims;
    uint32_t dims[TENSOR_MAX_DIMS];
    uint32_t nelems;

    // Values, and d(loss)/d(value) for each one. grad is NULL when the tensor
    // takes no part in backpropagation, which int32 tensors never do. In a
    // view, both point into another tensor's buffers.
    union
    {
        float *data;     // TENSOR_FLOAT32
        int32_t *idata;  // TENSOR_INT32
    };
    float *grad;

    // Optimiser state for a parameter, the same shape as the values: running
    // averages of the gradient and of its square, and the number of steps
    // taken. NULL until tensor_momentum (m only) or tensor_adam needs them.
    float *m;
    float *v;
    uint32_t steps;

    // How the tensor was made, so backprop can run the operation in reverse
    tensor_op_t op;
    tensor_t *a;
    tensor_t *b;
    uint32_t size; // OP_UNFOLD, OP_MAXPOOL2D
    uint8_t swap[2]; // OP_TRANSPOSE: the two dimensions, smallest first

    // Used by tensor_backward to order the graph
    bool visited;
    tensor_t *next;
};

// Allocate a tensor with a shape and no values set (zeroed)
tensor_t *tensor_alloc(tensor_pool_t *pool, tensor_dtype_t dtype, uint8_t ndims, const uint32_t *dims);

// Count dims up to the zero terminator, or return -1 if there are too many
int tensor_count_dims(const uint32_t *dims);

// Allocate a zeroed gradient buffer for a tensor. Returns false if the pool
// is full.
bool tensor_alloc_grad(tensor_pool_t *pool, tensor_t *t);

// Run one operation backwards: add its contribution to its inputs' gradients
void tensor_op_backward(tensor_t *t);

#endif
