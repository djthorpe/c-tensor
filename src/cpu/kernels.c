#include <math.h>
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

void cpu_matmul(uint32_t n, uint32_t k, uint32_t m,
                const float *a, bool ta, const float *b, bool tb,
                float *out, bool acc)
{
    for (uint32_t i = 0; i < n; i++)
    {
        for (uint32_t j = 0; j < m; j++)
        {
            float sum = 0;
            for (uint32_t p = 0; p < k; p++)
            {
                float av = ta ? a[p * n + i] : a[i * k + p];
                float bv = tb ? b[j * k + p] : b[p * m + j];
                sum += av * bv;
            }
            out[i * m + j] = acc ? out[i * m + j] + sum : sum;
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
