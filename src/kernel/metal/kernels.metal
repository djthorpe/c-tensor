// Kernels which run on the GPU. This is Metal's own language, which is like
// C++. It's compiled when the program first needs it: see metal.m.

#include <metal_stdlib>
using namespace metal;

// As for cpu_matmul. Must match metal.m.
struct matmul_args
{
    uint n, k, m;
    uint ta, tb; // Set if a or b is stored transposed
    uint acc;    // Set to add to out
};

///////////////////////////////////////////////////////////////////////////////
// MATRIX MULTIPLY
//
// out is cut into tiles of 32 x 32, and each is made by a group of 512 threads,
// with many groups running at once. A group can't keep going back to the main
// memory for every number: it's shared by the whole GPU, and far too slow. So
// it copies a tile of a and a tile of b into its own small, fast memory,
// multiplies those, adds the result to its running total, and moves on to the
// next pair of tiles.
//
// The GPU runs threads in teams of 32, called simdgroups, and each team can
// multiply two 8 x 8 blocks in one instruction. There are 16 teams in a group,
// so each looks after one of the 16 blocks in a tile.

constant uint TILE = 32;
constant uint BLOCK = 8;
constant uint THREADS = 512; // 16 teams of 32. Must match metal.m

// How b is stored. The kernel below is compiled once for each type, with a
// different value here. The numbers are those of tensor_dtype_t. See packed.c for
// what's in a block.
constant uint TYPE [[function_constant(0)]];
constant uint FLOAT16 = 2, Q8 = 3, Q4 = 4; // Anything else is float32
constant uint PACKED = 32;                 // Numbers in a block

static float unpack(device const uchar *b, ulong at)
{
    const uint i = at % PACKED;
    if (TYPE == FLOAT16)
    {
        return ((device const half *)b)[at];
    }
    if (TYPE == Q8)
    {
        device const uchar *block = b + at / PACKED * (2 + PACKED);
        return *(device const half *)block * (float)(char)block[2 + i];
    }
    if (TYPE == Q4)
    {
        device const uchar *block = b + at / PACKED * (2 + PACKED / 2);
        const uint two = block[2 + i % (PACKED / 2)];
        return *(device const half *)block * ((float)(i < PACKED / 2 ? two & 15 : two >> 4) - 8);
    }
    return ((device const float *)b)[at];
}

kernel void matmul(
    device const float *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant matmul_args &args [[buffer(3)]],
    threadgroup float *tile_a [[threadgroup(0)]],
    threadgroup float *tile_b [[threadgroup(1)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]], // Which thread this is
    uint team [[simdgroup_index_in_threadgroup]])
{
    // This group's tile starts at row, col, of one pair of matrices in a batch
    const uint row = group.y * TILE, col = group.x * TILE;
    a += (ulong)group.z * args.n * args.k;
    out += (ulong)group.z * args.n * args.m;

    // How far apart the rows and columns are in memory
    const ulong a_row = args.ta ? 1 : args.k, a_col = args.ta ? args.n : 1;
    const ulong b_row = args.tb ? 1 : args.m, b_col = args.tb ? args.k : 1;
    const ulong b_start = (ulong)group.z * args.k * args.m;

    // This team's block within the tile
    const uint block_row = team / 4 * BLOCK, block_col = team % 4 * BLOCK;
    simdgroup_float8x8 sum(0);

    // Count the tiles, as adding TILE to p could go past the largest uint
    const uint tiles = (args.k - 1) / TILE + 1;
    for (uint t = 0; t < tiles; t++)
    {
        const uint p = t * TILE;
        // Copy the next tiles, sharing the work between the threads. Beyond the
        // edges of a matrix, they're filled with zeros. If b is packed, this is
        // where it's unpacked: a row of its tile is exactly one block, or a column
        // if it's transposed.
        for (uint i = me; i < TILE * TILE; i += THREADS)
        {
            const uint y = i / TILE, x = i % TILE;
            tile_a[i] = row + y < args.n && p + x < args.k ? a[(row + y) * a_row + (p + x) * a_col] : 0;
            tile_b[i] = p + y < args.k && col + x < args.m ? unpack(b, b_start + (p + y) * b_row + (col + x) * b_col) : 0;
        }

        // Wait for every thread to finish copying
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < TILE; q += BLOCK)
        {
            simdgroup_float8x8 x, y;
            simdgroup_load(x, tile_a + block_row * TILE + q, TILE);
            simdgroup_load(y, tile_b + q * TILE + block_col, TILE);
            simdgroup_multiply_accumulate(sum, x, y, sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Put the blocks together, then copy out what's inside the matrix
    simdgroup_store(sum, tile_a + block_row * TILE + block_col, TILE);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = me; i < TILE * TILE; i += THREADS)
    {
        const uint y = row + i / TILE, x = col + i % TILE;
        if (y < args.n && x < args.m)
        {
            const ulong at = (ulong)y * args.m + x;
            out[at] = args.acc ? out[at] + tile_a[i] : tile_a[i];
        }
    }
}

///////////////////////////////////////////////////////////////////////////////
// SOFTMAX AND CROSS-ENTROPY
//
// Each row is worked out by one team of 32 threads, with many teams running at
// once. The threads share out the columns: the first takes columns 0, 32, 64 and
// so on. simd_max and simd_sum then combine the answers from the whole team.

// Must match metal.m
struct rows_args
{
    uint cols;
    float scale; // What it's for depends on the kernel
};

constant uint TEAM = 32;
constant int IGNORE = -1; // TENSOR_IGNORE

// The largest value in a row, and the sum of exp(value - largest). Subtracting
// the largest first keeps exp from overflowing.
static float2 row_max_expsum(device const float *row, uint cols, uint me)
{
    float largest = -INFINITY, sum = 0;
    for (uint j = me; j < cols; j += TEAM)
    {
        largest = max(largest, row[j]);
    }
    largest = simd_max(largest);
    for (uint j = me; j < cols; j += TEAM)
    {
        sum += exp(row[j] - largest);
    }
    return float2(largest, simd_sum(sum));
}

kernel void softmax(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant rows_args &args [[buffer(2)]],
    uint i [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    const ulong at = (ulong)i * args.cols;
    const float2 row = row_max_expsum(a + at, args.cols, me);
    for (uint j = me; j < args.cols; j += TEAM)
    {
        out[at + j] = exp(a[at + j] - row.x) / row.y;
    }
}

kernel void softmax_backward(
    device const float *y [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    const ulong at = (ulong)i * args.cols;
    float dot = 0;
    for (uint j = me; j < args.cols; j += TEAM)
    {
        dot += g[at + j] * y[at + j];
    }
    dot = simd_sum(dot);
    for (uint j = me; j < args.cols; j += TEAM)
    {
        out[at + j] += y[at + j] * (g[at + j] - dot);
    }
}

// The loss for each row
kernel void cross_entropy(
    device const float *logits [[buffer(0)]],
    device const int *labels [[buffer(1)]],
    device float *losses [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    device const float *values = logits + (ulong)i * args.cols;
    const float2 row = row_max_expsum(values, args.cols, me);
    if (me == 0)
    {
        losses[i] = labels[i] == IGNORE ? 0 : log(row.y) - (values[labels[i]] - row.x);
    }
}

kernel void cross_entropy_backward(
    device const float *logits [[buffer(0)]],
    device const int *labels [[buffer(1)]],
    device const float *g [[buffer(2)]], // Only one value
    device float *out [[buffer(3)]],
    constant rows_args &args [[buffer(4)]],
    uint i [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    if (labels[i] == IGNORE)
    {
        return;
    }
    const ulong at = (ulong)i * args.cols;
    const float2 row = row_max_expsum(logits + at, args.cols, me);
    for (uint j = me; j < args.cols; j += TEAM)
    {
        const float p = exp(logits[at + j] - row.x) / row.y;
        out[at + j] += g[0] * args.scale * (p - (j == (uint)labels[i] ? 1 : 0));
    }
}

///////////////////////////////////////////////////////////////////////////////
// LAYER NORMALISATION
//
// Each row is worked out by one team, as for softmax

// The mean of a row, and one over the square root of its variance. The GPU has
// no doubles, so to lose less in rounding, the mean is found again from how far
// the values are from the first answer, which are smaller numbers. The two parts
// of the mean are returned separately: adding them up would round it again.
static float3 row_mean_scale(device const float *row, uint cols, uint me)
{
    float sum = 0, rest = 0, variance = 0;
    for (uint j = me; j < cols; j += TEAM)
    {
        sum += row[j];
    }
    const float first = simd_sum(sum) / cols;
    for (uint j = me; j < cols; j += TEAM)
    {
        rest += row[j] - first;
    }
    rest = simd_sum(rest) / cols;
    for (uint j = me; j < cols; j += TEAM)
    {
        const float d = (row[j] - first) - rest;
        variance += d * d;
    }
    return float3(first, rest, 1 / sqrt(simd_sum(variance) / cols + 1e-5f));
}

kernel void layernorm(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant rows_args &args [[buffer(2)]],
    uint i [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    const ulong at = (ulong)i * args.cols;
    const float3 row = row_mean_scale(x + at, args.cols, me);
    for (uint j = me; j < args.cols; j += TEAM)
    {
        out[at + j] = (x[at + j] - row.x - row.y) * row.z;
    }
}

kernel void layernorm_backward(
    device const float *x [[buffer(0)]],
    device const float *y [[buffer(1)]],
    device const float *g [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant rows_args &args [[buffer(4)]],
    uint i [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    const ulong at = (ulong)i * args.cols;
    const float3 row = row_mean_scale(x + at, args.cols, me);
    float mean = 0, dot = 0;
    for (uint j = me; j < args.cols; j += TEAM)
    {
        mean += g[at + j];
        dot += g[at + j] * y[at + j];
    }
    mean = simd_sum(mean) / args.cols;
    dot = simd_sum(dot) / args.cols;
    for (uint j = me; j < args.cols; j += TEAM)
    {
        out[at + j] += (g[at + j] - mean - y[at + j] * dot) * row.z;
    }
}

///////////////////////////////////////////////////////////////////////////////
// ROOT MEAN SQUARE NORMALISATION
//
// The same without the mean. scale is epsilon. As above, a number over 1.8e19 is too large
// for a float once it's squared, and its row becomes zeros.

// One over the square root of the mean of a row's squares
static float row_rms_scale(device const float *row, constant rows_args &args, uint me)
{
    float sum = 0;
    for (uint j = me; j < args.cols; j += TEAM)
    {
        sum += row[j] * row[j];
    }
    return 1 / sqrt(simd_sum(sum) / args.cols + args.scale);
}

kernel void rmsnorm(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant rows_args &args [[buffer(2)]],
    uint i [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    const ulong at = (ulong)i * args.cols;
    const float scale = row_rms_scale(x + at, args, me);
    for (uint j = me; j < args.cols; j += TEAM)
    {
        out[at + j] = x[at + j] * scale;
    }
}

kernel void rmsnorm_backward(
    device const float *x [[buffer(0)]],
    device const float *y [[buffer(1)]],
    device const float *g [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant rows_args &args [[buffer(4)]],
    uint i [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    const ulong at = (ulong)i * args.cols;
    const float scale = row_rms_scale(x + at, args, me);
    float dot = 0;
    for (uint j = me; j < args.cols; j += TEAM)
    {
        dot += g[at + j] * y[at + j];
    }
    dot = simd_sum(dot) / args.cols;
    for (uint j = me; j < args.cols; j += TEAM)
    {
        out[at + j] += (g[at + j] - y[at + j] * dot) * scale;
    }
}

// The mean of the losses for each row, where scale is one over how many count.
// One team adds them up.
kernel void mean_loss(
    device const float *losses [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant rows_args &args [[buffer(2)]],
    uint me [[thread_index_in_threadgroup]])
{
    float sum = 0;
    for (uint i = me; i < args.cols; i += TEAM)
    {
        sum += args.scale * losses[i];
    }
    sum = simd_sum(sum);
    if (me == 0)
    {
        out[0] = sum;
    }
}

///////////////////////////////////////////////////////////////////////////////
// ADDING UP COLUMNS
//
// When b is smaller than a, and is used again for each row, its gradient is the
// sum over the rows. Here each team adds up one column, j, of g.

// Must match metal.m
struct reduce_args
{
    uint rows, cols;
    float scale;
};

kernel void reduce_acc(
    device const float *g [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant reduce_args &args [[buffer(2)]],
    uint j [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    float sum = 0;
    for (uint i = me; i < args.rows; i += TEAM)
    {
        sum += g[(ulong)i * args.cols + j];
    }
    sum = simd_sum(sum);
    if (me == 0)
    {
        out[j] += args.scale * sum;
    }
}

kernel void multiply_reduce_acc(
    device const float *g [[buffer(0)]],
    device const float *a [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant reduce_args &args [[buffer(3)]],
    uint j [[threadgroup_position_in_grid]],
    uint me [[thread_index_in_threadgroup]])
{
    float sum = 0;
    for (uint i = me; i < args.rows; i += TEAM)
    {
        sum += g[(ulong)i * args.cols + j] * a[(ulong)i * args.cols + j];
    }
    sum = simd_sum(sum);
    if (me == 0)
    {
        out[j] += sum;
    }
}

///////////////////////////////////////////////////////////////////////////////
// ONE THREAD FOR EACH VALUE
//
// Here no value depends on any other, so there's nothing to share out: each
// thread works out one value, number i. When b is smaller than a, it has cols
// values, which are used again for each row.

kernel void add(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = a[i] + args.scale * b[i % args.cols];
}

kernel void multiply(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = a[i] * b[i % args.cols];
}

kernel void multiply_acc(
    device const float *g [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    out[i] += g[i] * b[i % args.cols];
}

kernel void relu(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant rows_args &args [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = a[i] > 0 ? a[i] : 0;
}

kernel void relu_backward(
    device const float *x [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    out[i] += x[i] > 0 ? g[i] : 0;
}

// The tanh in gelu: see cpu_gelu. From 10 up it's 1 as a float, and a GPU's tanh
// can go wrong with large numbers, so stop there.
static float gelu_tanh(float x)
{
    return tanh(clamp(0.7978845608f * x * (1 + 0.044715f * x * x), -10.0f, 10.0f));
}

kernel void gelu(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant rows_args &args [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = 0.5f * a[i] * (1 + gelu_tanh(a[i]));
}

kernel void gelu_backward(
    device const float *x [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    // Far from zero, it's the same as relu. 1 - y * y should be zero there, but a
    // tiny error in it would be multiplied by x^3.
    const float y = gelu_tanh(x[i]);
    const float slope = 0.5f * (1 + y + x[i] * (1 - y * y) * 0.7978845608f * (1 + 3 * 0.044715f * x[i] * x[i]));
    out[i] += g[i] * (fabs(x[i]) < 6 ? slope : x[i] > 0 ? 1 : 0);
}

// Beyond 80 either way, e^-x is too large or too small for a float to matter. Below, it has
// to be exactly zero, as it's multiplied by x.
static float silu_sigmoid(float x)
{
    return x < -80 ? 0 : 1 / (1 + exp(-min(x, 80.0f)));
}

kernel void silu(
    device const float *a [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant rows_args &args [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = a[i] * silu_sigmoid(a[i]);
}

kernel void silu_backward(
    device const float *x [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    const float s = silu_sigmoid(x[i]);
    out[i] += g[i] * s * (1 + x[i] * (1 - s));
}

// As for cpu_rotate. Each thread works out one number of a pair. cols is how many
// numbers there are in turns.
kernel void rotate_pairs(
    device const float *a [[buffer(0)]],
    device const float *turns [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    const uint pair = i & ~1u, at = pair % args.cols;
    const float c = turns[at], s = turns[at + 1], x = a[pair], y = a[pair + 1];
    out[i] = i == pair ? x * c - y * s : x * s + y * c;
}

kernel void rotate_pairs_backward(
    device const float *g [[buffer(0)]],
    device const float *turns [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant rows_args &args [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    const uint pair = i & ~1u, at = pair % args.cols;
    const float c = turns[at], s = turns[at + 1], x = g[pair], y = g[pair + 1];
    out[i] += i == pair ? x * c + y * s : y * c - x * s;
}

// As for cpu_transpose. Must match metal.m.
struct transpose_args
{
    uint a, middle, b, inner;
    uint acc;
};

// Work out where value number i of the result came from. They're copied as
// uint, which is also 4 bytes, so that int32 isn't changed.
kernel void transpose(
    device const uint *x [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant transpose_args &args [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    uint rest = i;
    const uint inner = rest % args.inner;
    rest /= args.inner;
    const uint a = rest % args.a;
    rest /= args.a;
    const uint middle = rest % args.middle;
    rest /= args.middle;
    const uint b = rest % args.b, outer = rest / args.b;
    const uint value = x[(((outer * args.a + a) * args.middle + middle) * args.b + b) * args.inner + inner];
    out[i] = args.acc ? as_type<uint>(as_type<float>(out[i]) + as_type<float>(value)) : value;
}

kernel void add_acc(
    device const float *g [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant rows_args &args [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    out[i] += args.scale * g[i];
}

kernel void fill(
    device float *out [[buffer(0)]],
    constant rows_args &args [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = args.scale;
}
