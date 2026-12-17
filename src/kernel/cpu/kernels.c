#include <math.h>
#include <string.h>
#include "tensor_private.h"
#include "kernel/cpu/kernels.h"

///////////////////////////////////////////////////////////////////////////////
// ELEMENTWISE
//
// b[i % nb] is written as two loops: one for each time b is repeated, and one
// along it. Dividing to find the remainder takes longer than the arithmetic, and
// keeps the compiler from working out several values at once.

void cpu_add(uint32_t n, const float *a, uint32_t nb, const float *b, float *out)
{
    for (size_t i = 0; i < n; i += nb)
    {
        for (uint32_t j = 0; j < nb; j++)
        {
            out[i + j] = a[i + j] + b[j];
        }
    }
}

void cpu_sub(uint32_t n, const float *a, uint32_t nb, const float *b, float *out)
{
    for (size_t i = 0; i < n; i += nb)
    {
        for (uint32_t j = 0; j < nb; j++)
        {
            out[i + j] = a[i + j] - b[j];
        }
    }
}

void cpu_mul(uint32_t n, const float *a, uint32_t nb, const float *b, float *out)
{
    for (size_t i = 0; i < n; i += nb)
    {
        for (uint32_t j = 0; j < nb; j++)
        {
            out[i + j] = a[i + j] * b[j];
        }
    }
}

void cpu_axpy_acc(uint32_t n, float scale, const float *g, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] += scale * g[i];
    }
}

void cpu_fill_acc(uint32_t n, float value, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] += value;
    }
}

void cpu_reduce_acc(uint32_t n, float scale, const float *g, uint32_t nb, float *out)
{
    for (size_t i = 0; i < n; i += nb)
    {
        for (uint32_t j = 0; j < nb; j++)
        {
            out[j] += scale * g[i + j];
        }
    }
}

void cpu_mul_acc(uint32_t n, const float *g, uint32_t nb, const float *b, float *out)
{
    for (size_t i = 0; i < n; i += nb)
    {
        for (uint32_t j = 0; j < nb; j++)
        {
            out[i + j] += g[i + j] * b[j];
        }
    }
}

void cpu_mul_reduce_acc(uint32_t n, const float *g, const float *a, uint32_t nb, float *out)
{
    for (size_t i = 0; i < n; i += nb)
    {
        for (uint32_t j = 0; j < nb; j++)
        {
            out[j] += g[i + j] * a[i + j];
        }
    }
}

///////////////////////////////////////////////////////////////////////////////
// MATRIX MULTIPLY
//
// out[i][j] = sum over p of A[i][p] * B[p][j]
//
// A is n x k. Stored normally, A[i][p] is at a[i*k + p]; stored transposed
// (k x n), it's at a[p*n + i]. Likewise B[p][j] is b[p*m + j], or b[j*k + p]
// when transposed. Being able to read either layout is what makes backprop
// cheap: the gradients of a matmul are matmuls with a transposed input.

//
// The order of the loops doesn't change the answer, but it changes the speed a
// lot. The obvious order, finishing one out[i][j] at a time, walks down a
// column of B, jumping m floats on every step. Putting j innermost instead
// walks along a row of B and a row of out, which the compiler can turn into
// instructions that do several elements at once.
//
// The same idea decides the outer loops: go along A's rows as they're stored,
// so i then p normally, and p then i when A is transposed.

// out[j] += scale * row[j]
static inline void cpu_add_row(uint32_t m, float scale, const float *row, float *restrict out)
{
    for (uint32_t j = 0; j < m; j++)
    {
        out[j] += scale * row[j];
    }
}

// Sum of a[p * step] * b[p]. Adding floats in a different order changes the
// rounding, so the compiler won't do several at once by itself. Keeping eight
// separate sums gives it permission to.
float cpu_dot(uint32_t k, const float *a, size_t step, const float *b)
{
    float sums[8] = {0}, sum = 0;
    uint32_t p = 0;
    if (step == 1)
    {
        for (; k - p >= 8; p += 8)
        {
            for (uint32_t i = 0; i < 8; i++)
            {
                sums[i] += a[p + i] * b[p + i];
            }
        }
    }
    for (; p < k; p++)
    {
        sum += a[p * step] * b[p];
    }
    for (uint32_t i = 0; i < 8; i++)
    {
        sum += sums[i];
    }
    return sum;
}

void cpu_matmul(uint32_t n, uint32_t k, uint32_t m,
                const float *a, bool ta, const float *b, bool tb,
                float *restrict out, bool acc)
{
    if (!acc)
    {
        memset(out, 0, (size_t)n * m * sizeof(float));
    }
    if (tb)
    {
        // B's columns are contiguous, so the obvious order is the best one
        for (uint32_t i = 0; i < n; i++)
        {
            const float *row = ta ? a + i : a + (size_t)i * k;
            for (uint32_t j = 0; j < m; j++)
            {
                out[(size_t)i * m + j] += cpu_dot(k, row, ta ? n : 1, b + (size_t)j * k);
            }
        }
    }
    else if (ta)
    {
        for (uint32_t p = 0; p < k; p++)
        {
            for (uint32_t i = 0; i < n; i++)
            {
                cpu_add_row(m, a[(size_t)p * n + i], b + (size_t)p * m, out + (size_t)i * m);
            }
        }
    }
    else
    {
        for (uint32_t i = 0; i < n; i++)
        {
            for (uint32_t p = 0; p < k; p++)
            {
                cpu_add_row(m, a[(size_t)i * k + p], b + (size_t)p * m, out + (size_t)i * m);
            }
        }
    }
}

///////////////////////////////////////////////////////////////////////////////
// LOOKUP

void cpu_transpose(uint32_t outer, uint32_t a, uint32_t middle, uint32_t b, uint32_t inner, const void *x, void *out, bool acc)
{
    size_t size = (size_t)a * middle * b * inner;
    for (uint32_t o = 0; o < outer; o++)
    {
        for (uint32_t i = 0; i < a; i++)
        {
            for (uint32_t m = 0; m < middle; m++)
            {
                for (uint32_t j = 0; j < b; j++)
                {
                    size_t from = o * size + (((size_t)i * middle + m) * b + j) * inner;
                    size_t to = o * size + (((size_t)j * middle + m) * a + i) * inner;
                    for (uint32_t k = 0; k < inner; k++)
                    {
                        if (acc)
                        {
                            ((float *)out)[to + k] += ((const float *)x)[from + k];
                        }
                        else
                        {
                            // Both types are 4 bytes
                            memcpy((char *)out + (to + k) * 4, (const char *)x + (from + k) * 4, 4);
                        }
                    }
                }
            }
        }
    }
}

void cpu_gather(uint32_t n, uint32_t cols, const float *a, const int32_t *index, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        memcpy(out + (size_t)i * cols, a + (size_t)index[i] * cols, cols * sizeof(float));
    }
}

void cpu_gather_backward_acc(uint32_t n, uint32_t cols, const int32_t *index, const float *g, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        cpu_axpy_acc(cols, 1.0f, g + (size_t)i * cols, out + (size_t)index[i] * cols);
    }
}

///////////////////////////////////////////////////////////////////////////////
// IMAGES

void cpu_unfold(uint32_t n, uint32_t rows, uint32_t cols, uint32_t ch, uint32_t size, const float *x, float *out)
{
    int64_t half = size / 2;
    for (uint32_t i = 0; i < n; i++, x += (size_t)rows * cols * ch)
    {
        for (int64_t r = 0; r < rows; r++)
        {
            for (int64_t c = 0; c < cols; c++)
            {
                for (int64_t y = r - half; y <= r + half; y++)
                {
                    for (int64_t z = c - half; z <= c + half; z++, out += ch)
                    {
                        bool inside = y >= 0 && y < rows && z >= 0 && z < cols;
                        for (uint32_t k = 0; k < ch; k++)
                        {
                            out[k] = inside ? x[(y * cols + z) * ch + k] : 0;
                        }
                    }
                }
            }
        }
    }
}

// The same walk, adding each value back to the pixel it came from
void cpu_unfold_backward_acc(uint32_t n, uint32_t rows, uint32_t cols, uint32_t ch, uint32_t size, const float *g, float *out)
{
    int64_t half = size / 2;
    for (uint32_t i = 0; i < n; i++, out += (size_t)rows * cols * ch)
    {
        for (int64_t r = 0; r < rows; r++)
        {
            for (int64_t c = 0; c < cols; c++)
            {
                for (int64_t y = r - half; y <= r + half; y++)
                {
                    for (int64_t z = c - half; z <= c + half; z++, g += ch)
                    {
                        if (y < 0 || y >= rows || z < 0 || z >= cols)
                        {
                            continue;
                        }
                        for (uint32_t k = 0; k < ch; k++)
                        {
                            out[(y * cols + z) * ch + k] += g[k];
                        }
                    }
                }
            }
        }
    }
}

// The position, from the block's first value, of the largest value in a block
static size_t cpu_block_max(uint32_t cols, uint32_t ch, uint32_t size, const float *block)
{
    size_t best = 0;
    for (uint32_t y = 0; y < size; y++)
    {
        for (uint32_t z = 0; z < size; z++)
        {
            size_t at = ((size_t)y * cols + z) * ch;
            best = block[at] > block[best] ? at : best;
        }
    }
    return best;
}

void cpu_maxpool2d(uint32_t n, uint32_t rows, uint32_t cols, uint32_t ch, uint32_t size, const float *x, float *out)
{
    for (uint32_t i = 0; i < n; i++, x += (size_t)rows * cols * ch)
    {
        for (uint32_t r = 0; r < rows / size; r++)
        {
            for (uint32_t c = 0; c < cols / size; c++)
            {
                for (uint32_t k = 0; k < ch; k++)
                {
                    const float *block = x + ((size_t)r * cols + c) * size * ch + k;
                    *out++ = block[cpu_block_max(cols, ch, size, block)];
                }
            }
        }
    }
}

void cpu_maxpool2d_backward_acc(uint32_t n, uint32_t rows, uint32_t cols, uint32_t ch, uint32_t size, const float *x, const float *g, float *out)
{
    for (uint32_t i = 0; i < n; i++, x += (size_t)rows * cols * ch, out += (size_t)rows * cols * ch)
    {
        for (uint32_t r = 0; r < rows / size; r++)
        {
            for (uint32_t c = 0; c < cols / size; c++)
            {
                for (uint32_t k = 0; k < ch; k++)
                {
                    size_t at = ((size_t)r * cols + c) * size * ch + k;
                    out[at + cpu_block_max(cols, ch, size, x + at)] += *g++;
                }
            }
        }
    }
}

///////////////////////////////////////////////////////////////////////////////
// ACTIVATIONS

void cpu_tanh(uint32_t n, const float *a, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] = tanhf(a[i]);
    }
}

void cpu_sigmoid(uint32_t n, const float *a, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] = 1.0f / (1.0f + expf(-a[i]));
    }
}

void cpu_relu(uint32_t n, const float *a, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] = a[i] > 0 ? a[i] : 0;
    }
}

// sqrt(2 / pi)
#define GELU_SCALE 0.7978845608f
#define GELU_CUBE 0.044715f

void cpu_gelu(uint32_t n, const float *a, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        float x = a[i];
        out[i] = 0.5f * x * (1 + tanhf(GELU_SCALE * (x + GELU_CUBE * x * x * x)));
    }
}

void cpu_silu(uint32_t n, const float *a, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] = a[i] / (1 + expf(-a[i]));
    }
}

// d/dx tanh(x) = 1 - tanh(x)^2 = 1 - y^2
void cpu_tanh_backward_acc(uint32_t n, const float *y, const float *g, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] += (1.0f - y[i] * y[i]) * g[i];
    }
}

// d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x)) = y * (1 - y)
void cpu_sigmoid_backward_acc(uint32_t n, const float *y, const float *g, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] += y[i] * (1.0f - y[i]) * g[i];
    }
}

// d/dx relu(x) = 1 when x > 0, else 0
void cpu_relu_backward_acc(uint32_t n, const float *x, const float *g, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        // Reading g every time, needed or not, lets the compiler do several at once
        float value = g[i];
        out[i] += x[i] > 0 ? value : 0;
    }
}

// gelu(x) = 0.5 * x * (1 + y), where y = tanh(u) and u = scale * (x + cube * x^3).
// Both x and y change, so d/dx = 0.5 * (1 + y) + 0.5 * x * dy/dx, where
// dy/dx = (1 - y^2) * scale * (1 + 3 * cube * x^2). From 6 up, y is 1 as a float, so
// it's the same as relu. x^2 could be too large for a float there.
void cpu_gelu_backward_acc(uint32_t n, const float *x, const float *g, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        float square = x[i] * x[i];
        float y = tanhf(GELU_SCALE * x[i] * (1 + GELU_CUBE * square));
        float slope = 0.5f * (1 + y + x[i] * (1 - y * y) * GELU_SCALE * (1 + 3 * GELU_CUBE * square));
        out[i] += g[i] * (fabsf(x[i]) < 6 ? slope : x[i] > 0 ? 1 : 0);
    }
}

// silu(x) = x * s, where s = sigmoid(x) and ds/dx = s * (1 - s). Both x and s change,
// so d/dx = s + x * s * (1 - s)
void cpu_silu_backward_acc(uint32_t n, const float *x, const float *g, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        float s = 1 / (1 + expf(-x[i]));
        out[i] += g[i] * s * (1 + x[i] * (1 - s));
    }
}

///////////////////////////////////////////////////////////////////////////////
// REDUCTIONS

float cpu_sum(uint32_t n, const float *a)
{
    float sum = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        sum += a[i];
    }
    return sum;
}

double cpu_sum_squares(uint32_t n, const float *a)
{
    double sum = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        sum += (double)a[i] * a[i];
    }
    return sum;
}

float cpu_mse(uint32_t n, const float *y, const float *t)
{
    float sum = 0;
    for (uint32_t i = 0; i < n; i++)
    {
        float d = y[i] - t[i];
        sum += d * d;
    }
    return sum / n;
}

void cpu_diff_acc(uint32_t n, float scale, const float *y, const float *t, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] += scale * (y[i] - t[i]);
    }
}

///////////////////////////////////////////////////////////////////////////////
// SOFTMAX AND CROSS-ENTROPY
//
// exp() of a large score overflows a float, so each row's largest score is
// subtracted first. That doesn't change the result: exp(z - m) / sum exp(z - m)
// is exp(z) / sum exp(z), with exp(-m) cancelling top and bottom.

static float cpu_row_max(uint32_t cols, const float *row)
{
    float max = row[0];
    for (uint32_t j = 1; j < cols; j++)
    {
        max = row[j] > max ? row[j] : max;
    }
    return max;
}

// Returns sum of exp(row[j] - max)
static float cpu_row_expsum(uint32_t cols, const float *row, float max)
{
    float sum = 0;
    for (uint32_t j = 0; j < cols; j++)
    {
        sum += expf(row[j] - max);
    }
    return sum;
}

void cpu_softmax(uint32_t rows, uint32_t cols, const float *a, float *out)
{
    for (uint32_t i = 0; i < rows; i++)
    {
        const float *row = a + i * cols;
        float max = cpu_row_max(cols, row);
        float sum = cpu_row_expsum(cols, row, max);
        for (uint32_t j = 0; j < cols; j++)
        {
            out[i * cols + j] = expf(row[j] - max) / sum;
        }
    }
}

void cpu_softmax_backward_acc(uint32_t rows, uint32_t cols, const float *y, const float *g, float *out)
{
    for (uint32_t i = 0; i < rows; i++)
    {
        const float *yr = y + i * cols, *gr = g + i * cols;
        float dot = 0;
        for (uint32_t j = 0; j < cols; j++)
        {
            dot += gr[j] * yr[j];
        }
        for (uint32_t j = 0; j < cols; j++)
        {
            out[i * cols + j] += yr[j] * (gr[j] - dot);
        }
    }
}

// The mean of a row, and the square root of its variance. The variance has a
// little added, in case every value in the row is the same. Added up as doubles:
// in a long row of large values, floats would lose the differences between them.
static double cpu_row_mean(uint32_t cols, const float *row, double *stddev)
{
    double mean = 0, variance = 0;
    for (uint32_t j = 0; j < cols; j++)
    {
        mean += row[j];
    }
    mean /= cols;
    for (uint32_t j = 0; j < cols; j++)
    {
        variance += (row[j] - mean) * (row[j] - mean);
    }
    *stddev = sqrt(variance / cols + 1e-5);
    return mean;
}

void cpu_layernorm(uint32_t rows, uint32_t cols, const float *x, float *out)
{
    for (uint32_t i = 0; i < rows; i++)
    {
        const float *row = x + (size_t)i * cols;
        double stddev, mean = cpu_row_mean(cols, row, &stddev);
        for (uint32_t j = 0; j < cols; j++)
        {
            out[(size_t)i * cols + j] = (float)((row[j] - mean) / stddev);
        }
    }
}

void cpu_layernorm_backward_acc(uint32_t rows, uint32_t cols, const float *x, const float *y, const float *g, float *out)
{
    for (uint32_t i = 0; i < rows; i++)
    {
        const float *yr = y + (size_t)i * cols, *gr = g + (size_t)i * cols;
        double stddev, gmean = 0, dot = 0;
        cpu_row_mean(cols, x + (size_t)i * cols, &stddev);
        for (uint32_t j = 0; j < cols; j++)
        {
            gmean += gr[j];
            dot += (double)gr[j] * yr[j];
        }
        gmean /= cols;
        for (uint32_t j = 0; j < cols; j++)
        {
            out[(size_t)i * cols + j] += (float)((gr[j] - gmean - yr[j] * dot / cols) / stddev);
        }
    }
}

// sqrt(mean(x^2) + epsilon)
static double cpu_row_rms(uint32_t cols, float epsilon, const float *row)
{
    return sqrt(cpu_sum_squares(cols, row) / cols + epsilon);
}

void cpu_rmsnorm(uint32_t rows, uint32_t cols, float epsilon, const float *x, float *out)
{
    for (uint32_t i = 0; i < rows; i++)
    {
        const float *row = x + (size_t)i * cols;
        const double rms = cpu_row_rms(cols, epsilon, row);
        for (uint32_t j = 0; j < cols; j++)
        {
            out[(size_t)i * cols + j] = (float)(row[j] / rms);
        }
    }
}

void cpu_rmsnorm_backward_acc(uint32_t rows, uint32_t cols, float epsilon, const float *x, const float *y, const float *g, float *out)
{
    for (uint32_t i = 0; i < rows; i++)
    {
        const float *yr = y + (size_t)i * cols, *gr = g + (size_t)i * cols;
        const double rms = cpu_row_rms(cols, epsilon, x + (size_t)i * cols);
        double dot = 0;
        for (uint32_t j = 0; j < cols; j++)
        {
            dot += (double)gr[j] * yr[j];
        }
        for (uint32_t j = 0; j < cols; j++)
        {
            out[(size_t)i * cols + j] += (float)((gr[j] - yr[j] * dot / cols) / rms);
        }
    }
}

void cpu_rotate(uint32_t n, const float *a, uint32_t nt, const float *turns, float *out)
{
    for (uint32_t i = 0; i < n; i += 2)
    {
        const float c = turns[i % nt], s = turns[i % nt + 1], x = a[i], y = a[i + 1];
        out[i] = x * c - y * s;
        out[i + 1] = x * s + y * c;
    }
}

void cpu_rotate_backward_acc(uint32_t n, const float *g, uint32_t nt, const float *turns, float *out)
{
    for (uint32_t i = 0; i < n; i += 2)
    {
        const float c = turns[i % nt], s = turns[i % nt + 1];
        out[i] += g[i] * c + g[i + 1] * s;
        out[i + 1] += g[i + 1] * c - g[i] * s;
    }
}

// How many rows have a label
static uint32_t cpu_count_labels(uint32_t rows, const int32_t *labels)
{
    uint32_t count = 0;
    for (uint32_t i = 0; i < rows; i++)
    {
        count += labels[i] != TENSOR_IGNORE;
    }
    return count;
}

// -log(p[label]) = -log(exp(z[label] - max) / sum) = log(sum) - (z[label] - max)
float cpu_cross_entropy(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels)
{
    uint32_t count = cpu_count_labels(rows, labels);
    float loss = 0;
    for (uint32_t i = 0; i < rows; i++)
    {
        if (labels[i] == TENSOR_IGNORE)
        {
            continue;
        }
        const float *row = logits + i * cols;
        float max = cpu_row_max(cols, row);
        float sum = cpu_row_expsum(cols, row, max);
        loss += logf(sum) - (row[labels[i]] - max);
    }
    return count > 0 ? loss / count : 0;
}

void cpu_cross_entropy_backward_acc(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float g, float *out)
{
    uint32_t count = cpu_count_labels(rows, labels);
    if (count == 0)
    {
        return;
    }
    float scale = g / count;
    for (uint32_t i = 0; i < rows; i++)
    {
        if (labels[i] == TENSOR_IGNORE)
        {
            continue;
        }
        const float *row = logits + i * cols;
        float max = cpu_row_max(cols, row);
        float sum = cpu_row_expsum(cols, row, max);
        for (uint32_t j = 0; j < cols; j++)
        {
            float p = expf(row[j] - max) / sum;
            float onehot = (int32_t)j == labels[i] ? 1.0f : 0.0f;
            out[i * cols + j] += scale * (p - onehot);
        }
    }
}

void cpu_argmax(uint32_t rows, uint32_t cols, const float *a, int32_t *out)
{
    for (uint32_t i = 0; i < rows; i++)
    {
        const float *row = a + i * cols;
        int32_t best = 0;
        for (uint32_t j = 1; j < cols; j++)
        {
            best = row[j] > row[best] ? (int32_t)j : best;
        }
        out[i] = best;
    }
}

///////////////////////////////////////////////////////////////////////////////
// OPTIMISERS

void cpu_scale(uint32_t n, float scale, float *p)
{
    for (uint32_t i = 0; i < n; i++)
    {
        p[i] *= scale;
    }
}

void cpu_momentum(uint32_t n, float lr, float beta, const float *g, float *m, float *p)
{
    for (uint32_t i = 0; i < n; i++)
    {
        m[i] = beta * m[i] + (1.0f - beta) * g[i];
        p[i] -= lr * m[i];
    }
}

// The averages start at zero, so early on they're too small: after one step m
// is only 0.1 * g. After t steps the weights given to the gradients so far add
// up to 1 - beta^t rather than 1, so dividing by that puts it right. It matters
// less and less as t grows.
//
// epsilon only prevents a division by zero, when a value has had no gradient.
void cpu_adam(uint32_t n, float lr, float beta1, float beta2, uint32_t step, const float *g, float *m, float *v, float *p)
{
    const float epsilon = 1e-8f;
    float mscale = (float)(1.0 / (1.0 - pow(beta1, step)));
    float vscale = (float)(1.0 / (1.0 - pow(beta2, step)));
    for (uint32_t i = 0; i < n; i++)
    {
        m[i] = beta1 * m[i] + (1.0f - beta1) * g[i];
        v[i] = beta2 * v[i] + (1.0f - beta2) * g[i] * g[i];
        p[i] -= lr * (m[i] * mscale) / (sqrtf(v[i] * vscale) + epsilon);
    }
}
