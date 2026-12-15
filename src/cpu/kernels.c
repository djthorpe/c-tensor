#include <math.h>
#include <string.h>
#include "tensor_private.h"
#include "cpu/kernels.h"

///////////////////////////////////////////////////////////////////////////////
// ELEMENTWISE

void cpu_add(uint32_t n, const float *a, uint32_t nb, const float *b, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] = a[i] + b[i % nb];
    }
}

void cpu_sub(uint32_t n, const float *a, uint32_t nb, const float *b, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] = a[i] - b[i % nb];
    }
}

void cpu_mul(uint32_t n, const float *a, uint32_t nb, const float *b, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] = a[i] * b[i % nb];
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
    for (uint32_t i = 0; i < n; i++)
    {
        out[i % nb] += scale * g[i];
    }
}

void cpu_mul_acc(uint32_t n, const float *g, uint32_t nb, const float *b, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i] += g[i] * b[i % nb];
    }
}

void cpu_mul_reduce_acc(uint32_t n, const float *g, const float *a, uint32_t nb, float *out)
{
    for (uint32_t i = 0; i < n; i++)
    {
        out[i % nb] += g[i] * a[i];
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
// instructions that do several elements at once. When B is transposed its
// columns are already contiguous, so the obvious order is kept.

void cpu_matmul(uint32_t n, uint32_t k, uint32_t m,
                const float *a, bool ta, const float *b, bool tb,
                float *restrict out, bool acc)
{
    if (!acc)
    {
        memset(out, 0, (size_t)n * m * sizeof(float));
    }
    for (uint32_t i = 0; i < n; i++)
    {
        float *row = out + (size_t)i * m;
        if (tb)
        {
            for (uint32_t j = 0; j < m; j++)
            {
                const float *col = b + (size_t)j * k;
                float sum = 0;
                for (uint32_t p = 0; p < k; p++)
                {
                    sum += (ta ? a[(size_t)p * n + i] : a[(size_t)i * k + p]) * col[p];
                }
                row[j] += sum;
            }
        }
        else
        {
            for (uint32_t p = 0; p < k; p++)
            {
                float av = ta ? a[(size_t)p * n + i] : a[(size_t)i * k + p];
                const float *brow = b + (size_t)p * m;
                for (uint32_t j = 0; j < m; j++)
                {
                    row[j] += av * brow[j];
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
        out[i] += x[i] > 0 ? g[i] : 0;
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

// -log(p[label]) = -log(exp(z[label] - max) / sum) = log(sum) - (z[label] - max)
float cpu_cross_entropy(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels)
{
    float loss = 0;
    for (uint32_t i = 0; i < rows; i++)
    {
        const float *row = logits + i * cols;
        float max = cpu_row_max(cols, row);
        float sum = cpu_row_expsum(cols, row, max);
        loss += logf(sum) - (row[labels[i]] - max);
    }
    return loss / rows;
}

void cpu_cross_entropy_backward_acc(uint32_t rows, uint32_t cols, const float *logits, const int32_t *labels, float scale, float *out)
{
    for (uint32_t i = 0; i < rows; i++)
    {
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
