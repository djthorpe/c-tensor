#ifndef TENSOR_PRIVATE_CPU_KERNELS_H
#define TENSOR_PRIVATE_CPU_KERNELS_H

#include <tensor/tensor.h>

// Kernels do all the arithmetic. They work on plain float buffers and know
// nothing about tensors, pools or graphs, so another backend (a GPU, say)
// can supply its own versions of the same functions.
//
// Functions named *_acc ADD into their output rather than overwrite it,
// because gradients from different uses of a tensor add up.
//
// Broadcasting: in the binary elementwise kernels, a has n elements and b has
// nb, where nb divides n; b[i % nb] pairs with a[i].

// out[i] = a[i] (+,-,*) b[i % nb]
void cpu_add(uint32_t n, const float *a, uint32_t nb, const float *b, float *out);
void cpu_sub(uint32_t n, const float *a, uint32_t nb, const float *b, float *out);
void cpu_mul(uint32_t n, const float *a, uint32_t nb, const float *b, float *out);

// out[i] += scale * g[i]
void cpu_axpy_acc(uint32_t n, float scale, const float *g, float *out);

// out[i] += value
void cpu_fill_acc(uint32_t n, float value, float *out);

// out[i % nb] += scale * g[i]: sums a gradient back down to a broadcast input
void cpu_reduce_acc(uint32_t n, float scale, const float *g, uint32_t nb, float *out);

// out[i] += g[i] * b[i % nb]
void cpu_mul_acc(uint32_t n, const float *g, uint32_t nb, const float *b, float *out);

// out[i % nb] += g[i] * a[i]
void cpu_mul_reduce_acc(uint32_t n, const float *g, const float *a, uint32_t nb, float *out);

// Matrix multiply, out [n,m] = op(a) [n,k] x op(b) [k,m], where op() is a
// transpose when ta or tb is set: a is then stored [k,n], b stored [m,k].
// With acc set, the result is added to out. out must not overlap a or b.
void cpu_matmul(uint32_t n, uint32_t k, uint32_t m,
                const float *a, bool ta, const float *b, bool tb,
                float *restrict out, bool acc);

// Returns the sum of a[p * step] * b[p], for k values
float cpu_dot(uint32_t k, const float *a, size_t step, const float *b);

// Swap two dimensions, a and b. The others are merged, so the input is
// [outer, a, middle, b, inner] and out is [outer, b, middle, a, inner]. With acc
// set, the result is added to out, and both have to be float32. Otherwise the
// values are only moved, so they can be float32 or int32. Swapping twice gives
// back the original.
void cpu_transpose(uint32_t outer, uint32_t a, uint32_t middle, uint32_t b, uint32_t inner, const void *x, void *out, bool acc);

// Copy row index[i] of a to row i of out, and the reverse: add row i of g to
// row index[i] of out
void cpu_gather(uint32_t n, uint32_t cols, const float *a, const int32_t *index, float *out);
void cpu_gather_backward_acc(uint32_t n, uint32_t cols, const int32_t *index, const float *g, float *out);

// Pack float32 numbers into TENSOR_FLOAT16, TENSOR_Q8 or TENSOR_Q4, and the
// reverse: see packed.c. Except for float16, n must be a multiple of 32.
void cpu_pack(tensor_dtype_t dtype, size_t n, const float *in, void *out);
void cpu_unpack(tensor_dtype_t dtype, size_t n, const void *in, float *restrict out);

// How many bytes n numbers take. Also works for types which aren't packed.
size_t cpu_packed_size(tensor_dtype_t dtype, size_t n);

// As cpu_matmul and cpu_gather, when the matrix b, or the rows to copy, are
// packed. Gives exactly the same as unpacking them first, except that the rounding
// can differ when b is transposed with more than 4,096 values in a row.
void cpu_matmul_packed(uint32_t n, uint32_t k, uint32_t m, const float *a, tensor_dtype_t dtype, const void *b, bool tb, float *restrict out);
void cpu_gather_packed(uint32_t n, uint32_t cols, tensor_dtype_t dtype, const void *a, const int32_t *index, float *out);

// Images [n, rows, cols, ch]. Unfold copies the size x size patch around every
// pixel into a row of out, with zeros beyond the edges. Maxpool keeps the
// largest value in each size x size block.
void cpu_unfold(uint32_t n, uint32_t rows, uint32_t cols, uint32_t ch, uint32_t size, const float *x, float *out);
void cpu_unfold_backward_acc(uint32_t n, uint32_t rows, uint32_t cols, uint32_t ch, uint32_t size, const float *g, float *out);
void cpu_maxpool2d(uint32_t n, uint32_t rows, uint32_t cols, uint32_t ch, uint32_t size, const float *x, float *out);
void cpu_maxpool2d_backward_acc(uint32_t n, uint32_t rows, uint32_t cols, uint32_t ch, uint32_t size, const float *x, const float *g, float *out);

// Activations: out = f(a)
void cpu_tanh(uint32_t n, const float *a, float *out);
void cpu_sigmoid(uint32_t n, const float *a, float *out);
void cpu_relu(uint32_t n, const float *a, float *out);
void cpu_gelu(uint32_t n, const float *a, float *out);
void cpu_silu(uint32_t n, const float *a, float *out);

// Activation gradients, out += f'(x) * g, written using the forward output y
// where that's simplest
void cpu_tanh_backward_acc(uint32_t n, const float *y, const float *g, float *out);
void cpu_sigmoid_backward_acc(uint32_t n, const float *y, const float *g, float *out);
void cpu_relu_backward_acc(uint32_t n, const float *x, const float *g, float *out);
void cpu_gelu_backward_acc(uint32_t n, const float *x, const float *g, float *out);
void cpu_silu_backward_acc(uint32_t n, const float *x, const float *g, float *out);

// Sum of all elements
float cpu_sum(uint32_t n, const float *a);

// The sum of the squares of each value
double cpu_sum_squares(uint32_t n, const float *a);

// Mean squared error: sum of (y[i] - t[i])^2, divided by n
float cpu_mse(uint32_t n, const float *y, const float *t);

// out[i] += scale * (y[i] - t[i])
void cpu_diff_acc(uint32_t n, float scale, const float *y, const float *t, float *out);

// Softmax of each row of a [rows, cols] matrix
void cpu_softmax(uint32_t rows, uint32_t cols, const float *a, float *out);

// Softmax gradient, using its output y: out += y * (g - sum(g * y)), per row
void cpu_softmax_backward_acc(uint32_t rows, uint32_t cols, const float *y, const float *g, float *out);

// Layer normalisation: y = (x - mean) / sqrt(variance), for each row
void cpu_layernorm(uint32_t rows, uint32_t cols, const float *x, float *out);

// Layer normalisation gradient, using its input x and output y:
// out += (g - mean(g) - y * mean(g * y)) / sqrt(variance), per row
void cpu_layernorm_backward_acc(uint32_t rows, uint32_t cols, const float *x, const float *y, const float *g, float *out);

// Root mean square normalisation: y = x / sqrt(mean(x^2) + epsilon), for each row
void cpu_rmsnorm(uint32_t rows, uint32_t cols, float epsilon, const float *x, float *out);

// Its gradient, using its input x and output y:
// out += (g - y * mean(g * y)) / sqrt(mean(x^2) + epsilon), per row
void cpu_rmsnorm_backward_acc(uint32_t rows, uint32_t cols, float epsilon, const float *x, const float *y, const float *g, float *out);

// Turn each pair of numbers in a, as a point, by an angle. turns has nt numbers, the
// cosine and sine for each pair, which repeat along a.
void cpu_rotate(uint32_t n, const float *a, uint32_t nt, const float *turns, float *out);

// Its gradient: out += g, turned the other way
void cpu_rotate_backward_acc(uint32_t n, const float *g, uint32_t nt, const float *turns, float *out);

// Cross-entropy: mean of -log(softmax(row)[label]), over the rows whose label
// isn't TENSOR_IGNORE
float cpu_cross_entropy(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels);

// Cross-entropy gradient: out += g / count * (softmax(row) - onehot(label)),
// where count is how many rows aren't ignored
void cpu_cross_entropy_backward_acc(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float g, float *out);

// Index of the largest value in each row
void cpu_argmax(uint32_t rows, uint32_t cols, const float *a, int32_t *out);

// p[i] *= scale
void cpu_scale(uint32_t n, float scale, float *p);

// Optimisers: update the parameters p, and the running averages m (gradients)
// and v (squared gradients), from the gradients g. step counts from 1.
void cpu_momentum(uint32_t n, float lr, float beta, const float *g, float *m, float *p);
void cpu_adam(uint32_t n, float lr, float beta1, float beta2, uint32_t step, const float *g, float *m, float *v, float *p);

#endif
