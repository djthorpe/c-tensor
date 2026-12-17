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
    OP_MATMUL_T, // By the transpose of b
    OP_TANH,
    OP_SIGMOID,
    OP_RELU,
    OP_GELU,
    OP_SILU,
    OP_SUM,
    OP_MEAN,
    OP_MSE,
    OP_SOFTMAX,
    OP_CROSS_ENTROPY,
    OP_UNFOLD,
    OP_MAXPOOL2D,
    OP_TRANSPOSE,
    OP_LAYERNORM,
    OP_RMSNORM,
    OP_ROTATE, // By the angles in b
    OP_GATHER,
} tensor_op_t;

// Where a tensor's values or gradients go when a list of operations is run, and
// between which steps they're needed: see lazy.c
typedef struct tensor_buffer tensor_buffer_t;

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
        void *packed;    // The others: see packed.c
    };
    float *grad;

    // Set if it takes part in backpropagation, even before there's room for grad
    bool needs_grad;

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
    float epsilon; // OP_RMSNORM
    uint8_t swap[2]; // OP_TRANSPOSE: the two dimensions, smallest first
    size_t offset; // OP_VIEW: where it starts in a

    // When operations are put in a list to run later: whether it's still
    // waiting, whether to keep the result, its place in the list, and where its
    // values and gradients go. Until it has run, data and grad are NULL.
    bool pending;
    bool keep;
    uint32_t step;
    tensor_t *later;
    tensor_buffer_t *value_buffer;
    tensor_buffer_t *grad_buffer;

    // Used by tensor_backward to order the graph
    bool visited;
    tensor_t *next;
};

// Allocate a tensor with a shape, but no buffer for its values
tensor_t *tensor_alloc_shape(tensor_pool_t *pool, tensor_dtype_t dtype, uint8_t ndims, const uint32_t *dims);

// Allocate a tensor with a shape and no values set (zeroed)
tensor_t *tensor_alloc(tensor_pool_t *pool, tensor_dtype_t dtype, uint8_t ndims, const uint32_t *dims);

// Whether a type is packed, so that its numbers can't be read one at a time
bool tensor_is_packed(tensor_dtype_t dtype);

// Whether a tensor of this shape can have this type: blocks have to fit its rows
bool tensor_fits(tensor_dtype_t dtype, uint8_t ndims, const uint32_t *dims);

// Count dims up to the zero terminator, or return -1 if there are too many
int tensor_count_dims(const uint32_t *dims);

// Allocate a zeroed gradient buffer for a tensor. Returns false if the pool
// is full.
bool tensor_alloc_grad(tensor_pool_t *pool, tensor_t *t);

// Run one operation: work out t's values from its inputs
void tensor_op_forward(tensor_t *t);

// Run one operation backwards: add its contribution to its inputs' gradients
void tensor_op_backward(tensor_t *t);

// Set every value, on the GPU if there's a batch
void tensor_fill(uint32_t n, float value, float *out);

// Roughly how many multiplications an operation does, and whether the GPU can do
// it when it's in a batch
double tensor_op_work(const tensor_t *t);
bool tensor_op_has_kernel(const tensor_t *t);

// Whether a list with this many multiplications is worth sending to the GPU, when
// the CPU has to wait this many times in the middle
bool tensor_list_worth(double work, uint32_t waits);

// Which values tensor_op_backward reads: those of t, a and b
void tensor_op_backward_reads(const tensor_t *t, bool *self, bool *a, bool *b);

// Returns true if a tensor can be the input to an operation in this pool: it has
// values, or it will have by the time the operation runs
bool tensor_ready(tensor_pool_t *pool, const tensor_t *t);

// Put the result of an operation in its pool's list, to run later
void tensor_list_add(tensor_t *t);

// Run everything in a pool's list, keeping t. If back isn't NULL, t is the loss,
// and back is every tensor it depends on, in the order to go backwards.
bool tensor_list_run(tensor_pool_t *pool, tensor_t *t, tensor_t *back);

#endif
