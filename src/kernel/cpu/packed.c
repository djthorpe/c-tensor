#include <math.h>
#include <string.h>
#include "tensor_private.h"
#include "kernel/cpu/kernels.h"

///////////////////////////////////////////////////////////////////////////////
// PACKED NUMBERS
//
// Three ways to store numbers in less memory than float32, all the same as in
// GGUF files. They're less precise, so packing a number and unpacking it gives
// one which is only close.
//
// TENSOR_FLOAT16 is a smaller float: 1 bit for the sign, 5 for the exponent and
// 10 for the digits, where float32 has 1, 8 and 23.
//
// TENSOR_Q8 and TENSOR_Q4 store a block of 32 numbers as one scale, which is a
// float16, and 32 small integers. Each number is its integer times the scale:
//
//     TENSOR_Q8 (Q8_0): 2 + 32 bytes, integers from -127 to 127
//     TENSOR_Q4 (Q4_0): 2 + 16 bytes, integers from -8 to 7
//
// The scale is chosen so that the largest number in the block just fits. A block
// has its own, so one large number only makes the 31 next to it less precise.

#define BLOCK TENSOR_BLOCK
#define Q8_SIZE (2 + BLOCK)
#define Q4_SIZE (2 + BLOCK / 2)

///////////////////////////////////////////////////////////////////////////////
// FLOAT16
//
// The exponent of a float32 is stored with 127 added to it, and a float16's with
// 15 added. So after moving the bits across, the number is wrong by a factor of
// 2^112, and multiplying puts that right. It works for the smallest numbers too,
// which are stored in a different way.

static uint16_t float16_pack(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint16_t sign = (uint16_t)(bits >> 16 & 0x8000);
    if (isnan(value))
    {
        return sign | 0x7E00;
    }
    if (fabsf(value) >= 65520.0f)
    {
        return sign | 0x7C00; // Too large, so it's infinity
    }
    if (fabsf(value) < 0x1p-14f)
    {
        // The smallest numbers have no exponent: they're a multiple of 2^-24
        return sign | (uint16_t)rintf(fabsf(value) * 0x1p24f);
    }
    float scaled = fabsf(value) * 0x1p-112f;
    memcpy(&bits, &scaled, sizeof(bits));

    // Drop the last 13 bits, rounding to the nearest. Halfway goes to the even one.
    return sign | (uint16_t)((bits + 0x0FFF + (bits >> 13 & 1)) >> 13);
}

static inline float float16_unpack(uint16_t half)
{
    uint32_t bits = (uint32_t)(half & 0x7FFF) << 13;
    float value;
    memcpy(&value, &bits, sizeof(value));
    value *= 0x1p112f;
    memcpy(&bits, &value, sizeof(bits));
    bits |= (half & 0x7C00) == 0x7C00 ? 0x7F800000 : 0; // Infinity, or NAN
    bits |= (uint32_t)(half & 0x8000) << 16;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

///////////////////////////////////////////////////////////////////////////////
// BLOCKS

static void q8_pack(const float *in, uint8_t *out)
{
    float largest = 0;
    for (int i = 0; i < BLOCK; i++)
    {
        largest = fmaxf(largest, fabsf(in[i]));
    }
    float scale = largest / 127, inverse = scale != 0 ? 1 / scale : 0;
    uint16_t half = float16_pack(scale);
    memcpy(out, &half, sizeof(half));
    for (int i = 0; i < BLOCK; i++)
    {
        out[2 + i] = (uint8_t)(int8_t)roundf(in[i] * inverse);
    }
}

static void q8_unpack(const uint8_t *restrict in, float *restrict out)
{
    uint16_t half;
    memcpy(&half, in, sizeof(half));
    float scale = float16_unpack(half);
    for (int i = 0; i < BLOCK; i++)
    {
        out[i] = scale * (int8_t)in[2 + i];
    }
}

// There's one more integer below zero than above it. So whichever number is
// furthest from zero becomes -8, with a negative scale if it's above zero.
static void q4_pack(const float *in, uint8_t *out)
{
    float furthest = 0;
    for (int i = 0; i < BLOCK; i++)
    {
        furthest = fabsf(in[i]) > fabsf(furthest) ? in[i] : furthest;
    }
    float scale = furthest / -8, inverse = scale != 0 ? 1 / scale : 0;
    uint16_t half = float16_pack(scale);
    memcpy(out, &half, sizeof(half));

    // Each is stored with 8 added, so it's from 0 to 15. A byte holds one from the
    // first half of the block, and one from the second.
    uint8_t packed[BLOCK];
    for (int i = 0; i < BLOCK; i++)
    {
        int value = (int)(in[i] * inverse + 8.5f);
        packed[i] = (uint8_t)(value > 15 ? 15 : value);
    }
    for (int i = 0; i < BLOCK / 2; i++)
    {
        out[2 + i] = (uint8_t)(packed[i] | packed[BLOCK / 2 + i] << 4);
    }
}

static void q4_unpack(const uint8_t *restrict in, float *restrict out)
{
    uint16_t half;
    memcpy(&half, in, sizeof(half));
    float scale = float16_unpack(half);

    // In two loops, as then the compiler can do many at once of each
    for (int i = 0; i < BLOCK / 2; i++)
    {
        out[i] = scale * (float)((in[2 + i] & 15) - 8);
    }
    for (int i = 0; i < BLOCK / 2; i++)
    {
        out[BLOCK / 2 + i] = scale * (float)((in[2 + i] >> 4) - 8);
    }
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

size_t cpu_packed_size(tensor_dtype_t dtype, size_t n)
{
    switch (dtype)
    {
    case TENSOR_FLOAT16:
        return n * sizeof(uint16_t);
    case TENSOR_Q8:
        return n / BLOCK * Q8_SIZE;
    case TENSOR_Q4:
        return n / BLOCK * Q4_SIZE;
    default:
        return n * sizeof(float); // Not packed: float32 or int32
    }
}

void cpu_pack(tensor_dtype_t dtype, size_t n, const float *in, void *out)
{
    uint8_t *bytes = out;
    if (dtype == TENSOR_FLOAT16)
    {
        for (size_t i = 0; i < n; i++)
        {
            uint16_t half = float16_pack(in[i]);
            memcpy(bytes + i * sizeof(half), &half, sizeof(half));
        }
        return;
    }
    for (size_t i = 0; i < n / BLOCK; i++)
    {
        if (dtype == TENSOR_Q8)
        {
            q8_pack(in + i * BLOCK, bytes + i * Q8_SIZE);
        }
        else
        {
            q4_pack(in + i * BLOCK, bytes + i * Q4_SIZE);
        }
    }
}

void cpu_unpack(tensor_dtype_t dtype, size_t n, const void *in, float *restrict out)
{
    const uint8_t *restrict bytes = in;
    if (dtype == TENSOR_FLOAT16)
    {
        for (size_t i = 0; i < n; i++)
        {
            uint16_t half;
            memcpy(&half, bytes + i * sizeof(half), sizeof(half));
            out[i] = float16_unpack(half);
        }
        return;
    }
    for (size_t i = 0; i < n / BLOCK; i++)
    {
        if (dtype == TENSOR_Q8)
        {
            q8_unpack(bytes + i * Q8_SIZE, out + i * BLOCK);
        }
        else
        {
            q4_unpack(bytes + i * Q4_SIZE, out + i * BLOCK);
        }
    }
}

// Unpacking takes longer than multiplying. So unpack one tile of b at a time, and
// use it for every row of a before going on to the next. A tile is small enough
// to stay in the fast memory next to the processor.
#define TILE_ROWS 16
#define TILE_COLS (8 * BLOCK)

// When b is stored transposed, each of its rows makes one column of the result. So
// unpack a row, and multiply it by every row of a. A very long one is done in parts.
static void cpu_matmul_packed_t(uint32_t n, uint32_t k, uint32_t m, const float *a, tensor_dtype_t dtype, const uint8_t *b, float *restrict out)
{
    float tile[TILE_ROWS * TILE_COLS];
    for (uint32_t j = 0; j < m; j++)
    {
        for (uint32_t p = 0; p < k; p += TILE_ROWS * TILE_COLS)
        {
            uint32_t cols = k - p < TILE_ROWS * TILE_COLS ? k - p : TILE_ROWS * TILE_COLS;
            cpu_unpack(dtype, cols, b + cpu_packed_size(dtype, (size_t)j * k + p), tile);
            for (uint32_t i = 0; i < n; i++)
            {
                out[(size_t)i * m + j] += cpu_dot(cols, a + (size_t)i * k + p, 1, tile);
            }
        }
    }
}

void cpu_matmul_packed(uint32_t n, uint32_t k, uint32_t m, const float *a, tensor_dtype_t dtype, const void *b, bool tb, float *restrict out)
{
    const uint8_t *bytes = b;
    float tile[TILE_ROWS][TILE_COLS];
    memset(out, 0, (size_t)n * m * sizeof(float));
    if (tb)
    {
        cpu_matmul_packed_t(n, k, m, a, dtype, bytes, out);
        return;
    }
    for (uint32_t p = 0; p < k; p += TILE_ROWS)
    {
        uint32_t rows = k - p < TILE_ROWS ? k - p : TILE_ROWS;
        for (uint32_t j = 0; j < m; j += TILE_COLS)
        {
            uint32_t cols = m - j < TILE_COLS ? m - j : TILE_COLS;
            for (uint32_t r = 0; r < rows; r++)
            {
                cpu_unpack(dtype, cols, bytes + cpu_packed_size(dtype, (size_t)(p + r) * m + j), tile[r]);
            }
            for (uint32_t i = 0; i < n; i++)
            {
                for (uint32_t r = 0; r < rows; r++)
                {
                    cpu_axpy_acc(cols, a[(size_t)i * k + p + r], tile[r], out + (size_t)i * m + j);
                }
            }
        }
    }
}

void cpu_gather_packed(uint32_t n, uint32_t cols, tensor_dtype_t dtype, const void *a, const int32_t *index, float *out)
{
    const uint8_t *bytes = a;
    for (uint32_t i = 0; i < n; i++)
    {
        cpu_unpack(dtype, cols, bytes + cpu_packed_size(dtype, (size_t)index[i] * cols), out + (size_t)i * cols);
    }
}
