# Storing a network in fewer bits

A network is mostly a long list of numbers, its weights. In the other examples, each weight is a float32, which takes 32 bits: 4 bytes. This example stores the weights of the network from [books_gpt](../books_gpt/README.md) in 16, 8 and 4 bits. This is called **quantisation**.

```bash
make CTENSOR_METAL=ON quantisation
```

It takes about 15 seconds with a Mac's GPU. Without one it takes about a minute, and reads only a tenth of the text to test the network. If you haven't run `books_gpt`, it trains that network first, which takes longer. These are the results on an M4 Max:

```
The whole network, tested on 391168 tokens with the GPU:

  weights      file   test loss  perplexity   to read 2048 tokens   to write one
  float32   21.2 MB      4.0508        57.4               6.2 ms        0.46 ms
  float16   10.7 MB      4.0508        57.4               6.1 ms        1.06 ms
  8 bits     5.8 MB      4.0508        57.4               6.4 ms        0.59 ms
  4 bits     3.1 MB      4.0581        57.9               6.5 ms        1.27 ms
```

The last file is a seventh of the size, and the network is nearly as good.

## Why do this?

**So that it fits in memory.** A network has to be in memory to be used. The one here is tiny, but these are [two sizes of Llama 3.1](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md):

| Weights | float32 | `Q4_K_M`, about 5 bits each |
| --- | --- | --- |
| 8 billion | 32 GB | 4.9 GB |
| 70 billion | 281 GB | 43 GB |

Packed, the smaller one fits on an ordinary laptop. That's how people run models like these at home.

**Large networks get faster too.** To write one token, a network reads every one of its weights. When there are gigabytes of them, the processor spends most of its time waiting for memory, so fewer bytes means less waiting. The page above has the 8 billion weights writing 29 tokens each second in float16, 51 in 8 bits, and 72 in about 5 bits.

The network here doesn't. It's so small that memory keeps up, and unpacking the numbers is extra work. See [below](#unpacking-on-the-gpu) for why that hardly shows when it reads, but does when it writes.

## How to store a number in 4 bits

4 bits can only be one of 16 things, such as the integers from -8 to 7. Weights are numbers like -0.1428. So they're stored as an integer and a **scale**, which is what to multiply it by.

One scale for a whole network wouldn't work well. A single large weight would need a large scale, and then all the small ones would be rounded to zero. So the weights are cut into **blocks** of 32, and each block has its own scale.

This is the first block of the network:

```
One block of 32 weights. The furthest from zero is 0.3353, so the scale is 0.3353 / -8 = -0.04191

    weight   / scale   rounded   x scale     error
   -0.0038      0.09         0    0.0000    0.0038
   -0.1428      3.41         3   -0.1257    0.0171
   -0.0306      0.73         1   -0.0419   -0.0114
    0.0111     -0.27         0    0.0000   -0.0111
    0.0138     -0.33         0    0.0000   -0.0138
   -0.1702      4.06         4   -0.1677    0.0025
   -0.0679      1.62         2   -0.0838   -0.0160
   -0.0099      0.24         0    0.0000    0.0099
  ... and 24 more

  128 bytes as float32, and 18 packed
```

Only the "rounded" column is stored, and the scale. The "x scale" column is what the network gets back when it needs the weight.

The scale is chosen so that the largest weight just fits. It's negative here because there's one more integer below zero than above it, so the largest is always stored as -8.

The other two ways are:

- **8 bits** works the same, but the integers go from -127 to 127, so the steps between them are about 16 times smaller.
- **float16** is a smaller kind of float. It has no blocks. Each number has 10 bits for its digits, where float32 has 23.

## What does losing precision mean?

Most of the numbers above are wrong by a tenth or more, and some have become zero. So why does the network still work?

Each number it works out is a sum of hundreds of weights, times their inputs. Some weights are now a little too high, and others a little too low. Added up, most of the errors cancel out.

In practice, you notice four things:

**It's slightly less sure of the right token.** [Perplexity](../books_gpt/README.md) goes from 57.4 to 57.9 with 4 bits. That's as if it were choosing between 57.9 tokens each time, instead of 57.4. With 16 or 8 bits, there's no difference worth measuring.

**It writes something else.** All four start with the same prompt, and use the same random numbers:

| Weights | It was a dark night, and ... |
| --- | --- |
| float32 | ... I heard nothing at the making one or two--and for the rest of the evening it was near |
| float16 | ... I heard nothing at the value of the church. |
| 8 bits | ... I heard nothing at the family from the house of the evening |
| 4 bits | ... that on these words on the walls. |

Even a tiny change to the chances can pick another token, and everything after it follows from that. The texts are different, but none is clearly better or worse.

**Some weights need more bits than others.** In [GPT-2](../gpt2/README.md#the-shared-table-needs-more-bits), one table has to keep 8 bits when the rest have 4, or it stops working.

**There's a cliff.** Each bit you take away makes the steps between numbers twice as large. Rounded to 2 bits in the same way, this network's perplexity goes up by a quarter. 4 bits is about as low as most people go.

## Using a packed network

```c
nn_save_as(net, "books-q4.gguf", TENSOR_Q4);
nn_t *packed = nn_load(pool, rng, "books-q4.gguf");
```

The weights stay packed in memory. [Matrix multiplication](../../src/kernel/cpu/packed.c) unpacks a small tile of them, uses it, and goes on to the next, so there's never a full-size copy. The numbers it works out on the way are float32, as always.

Only the large matrices are packed. Biases and [layernorm](../names_attention/README.md) are a tiny part of the network, so they stay as they are.

**Train first, then pack.** Training changes each weight by a tiny amount at each step, much less than the steps between the packed numbers. They'd be rounded straight back to where they were. So a packed network can be used, but not trained.

## Unpacking on the GPU

The [GPU's kernel](../metal/README.md#the-kernel) cuts matrices into tiles of 32 × 32, and copies each tile into a small, fast memory before it multiplies. A block is 32 numbers, so each row of a tile is exactly one block. The weights are unpacked during that copy, and nothing else has to change.

Each number is unpacked once, and then used 32 times. So reading 2,048 tokens takes only about 5% longer with 4 bits.

Writing is different. It goes one token at a time, so each weight is unpacked, used once, and forgotten. There's also too little work to be worth sending to the GPU, so the CPU does it. That's why the last column goes up so much more.

## In the real world

These files are [GGUF](../digits/README.md), and the three ways of packing are the same as in llama.cpp, where they're called `F16`, `Q8_0` and `Q4_0`. If you download a model, you'll see names like these in the list of files:

| Name | What it is |
| --- | --- |
| `Q8_0`, `Q4_0` | The simple blocks from this example. They were the first. |
| `Q4_K_M`, `Q5_K_S` | **K-quants.** Blocks in groups, where the scales are packed too. Some of the weights get more bits than others. |
| `IQ2_XS`, `IQ3_M` | **I-quants.** Mostly for 3 bits and below. A group of weights is stored as the number of the closest pattern in a fixed list. |

`Q4_K_M` is a common choice. For a [network with 7 billion weights](https://github.com/ggml-org/llama.cpp/pull/1684), it raised the perplexity from 5.91 to 5.96. `Q2_K`, with the fewest bits, raised it to 6.78.

You may also see **imatrix**, short for importance matrix. It isn't another way to store numbers. Before packing, the network reads some text, to find out which weights matter most. Then the rounding is chosen to be kinder to those.

## Small processors

The computer in a washing machine or a toy has far less memory than a laptop. A Raspberry Pi Pico has 264 KB, and a [Pico 2](https://www.raspberrypi.com/documentation/microcontrollers/rp2350.html) has 520 KB. There, quantisation can decide whether a network runs at all. The one which reads [digits](../digits/README.md) has 9,098 weights and biases: 36 KB as float32, and about 10 KB in 8 bits.

Many of these processors also have no **FPU**, the part which works with floats. The first Pico doesn't. It can still use floats, but every multiplication takes many instructions instead of one.

Packing the weights like this doesn't solve that. They're stored as integers, but each block has a scale which is a float, and so are all the sums. A network for a processor without an FPU has to go further:

- The numbers in between are 8-bit integers too, not only the weights.
- They're added up in 32-bit integers, which don't overflow as easily.
- Multiplying by a scale is done with integers as well. For example, multiplying by 0.3 is nearly the same as multiplying by 77 and dividing by 256. Dividing by 256 only moves the bits along by 8 places, which any processor does quickly.

To choose those scales, you have to know how large the numbers in between get, so you run the network on some examples first. That's for a later example ([#18](https://github.com/djthorpe/c-tensor/issues/18)).

## What limits it

- **Unpacking could be faster on the CPU.** The code is written to be easy to read. Many processors have an instruction which unpacks several float16 numbers at once, and others which multiply 8-bit integers without making them floats first.
- **Looking up tokens is done by the CPU.** It only unpacks the rows it needs, which is very little work.
- **This network is small to begin with,** so there isn't much to save. It matters far more for [GPT-2](../gpt2/README.md), which has 124 million weights.

The program exits with a failure if the losses aren't close to each other: within 0.01 for 16 and 8 bits, and 0.05 for 4.
