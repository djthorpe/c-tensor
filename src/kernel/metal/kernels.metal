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

kernel void matmul(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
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
    b += (ulong)group.z * args.k * args.m;
    out += (ulong)group.z * args.n * args.m;

    // How far apart the rows and columns are in memory
    const ulong a_row = args.ta ? 1 : args.k, a_col = args.ta ? args.n : 1;
    const ulong b_row = args.tb ? 1 : args.m, b_col = args.tb ? args.k : 1;

    // This team's block within the tile
    const uint block_row = team / 4 * BLOCK, block_col = team % 4 * BLOCK;
    simdgroup_float8x8 sum(0);

    // Count the tiles, as adding TILE to p could go past the largest uint
    const uint tiles = (args.k - 1) / TILE + 1;
    for (uint t = 0; t < tiles; t++)
    {
        const uint p = t * TILE;
        // Copy the next tiles, sharing the work between the threads. Beyond the
        // edges of a matrix, they're filled with zeros.
        for (uint i = me; i < TILE * TILE; i += THREADS)
        {
            const uint y = i / TILE, x = i % TILE;
            tile_a[i] = row + y < args.n && p + x < args.k ? a[(row + y) * a_row + (p + x) * a_col] : 0;
            tile_b[i] = p + y < args.k && col + x < args.m ? b[(p + y) * b_row + (col + x) * b_col] : 0;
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
