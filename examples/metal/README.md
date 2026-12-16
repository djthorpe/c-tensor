# Using the GPU of a Mac

Every example so far has run on the CPU, the main processor. This one hands the biggest job, multiplying matrices, to the **GPU**: the graphics processor. It compares how long each takes.

```bash
make CTENSOR_METAL=ON metal
```

It takes about 30 seconds, and needs a Mac with Apple silicon (M1 or later). **Metal** is Apple's way of writing programs for its GPUs. Computers with other GPUs need other ways, such as CUDA for NVIDIA, which aren't here yet ([#17](https://github.com/djthorpe/c-tensor/issues/17)).

## Why now?

The last example, [names_gpt](../names_gpt/README.md), didn't need a GPU. Its network is tiny, with 21,363 parameters, and trains in 12 seconds. But names are as far as it can go. Writing sentences needs a bigger network, and the work grows much faster than you might expect.

This is one step of training, which is one batch, on an M4 Max:

```
  width  layers  parameters        CPU   with GPU
     28       2       23529       4 ms       4 ms    1.0 times faster
    128       4      816193     424 ms      68 ms    6.2 times faster
    256       4     3221569    1648 ms     137 ms   12.1 times faster
    384       6    10786625    5564 ms     339 ms   16.4 times faster
```

The first is the size of `names_gpt`. The last is still small: GPT-2 small has 124 million parameters. But on the CPU each step takes five and a half seconds. Training takes thousands of steps, and 5,000 of them would take nearly eight hours. With the GPU, it's under half an hour.

That's against our own CPU code, which is far from the best a CPU can do: see [below](#cpus-can-do-this-too).

## Why a GPU is good at this

Multiplying matrices is a lot of small, separate sums. Each number in the result is a row of one matrix times a column of the other, added up. None of them needs to wait for another.

A CPU core is quick, but with ordinary instructions it does only a few of these at once. A GPU has thousands of slower workers, called **threads**, which all do the same thing to different numbers. That's useless for most programs, and perfect for this one.

In the GPT with 10.8 million parameters, 94% of the CPU's time goes on multiplying matrices. So that's the only thing that has been moved to the GPU so far.

## The kernel

A function which runs on the GPU is called a **kernel**. This one is in [kernels.metal](../../src/kernel/metal/kernels.metal), in Metal's own language, which looks like C++.

The simplest kernel would give each number in the result its own thread. It works, but for two 1024 × 1024 matrices it's only about 9 times faster than the CPU. The threads spend most of their time waiting for numbers to arrive from memory, as they all want different ones at once.

So the work is cut into **tiles** of 32 × 32:

```mermaid
flowchart LR
    a["tile of a<br/>32 x 32"] -->|"copy"| f["fast memory<br/>next to the threads"]
    b["tile of b<br/>32 x 32"] -->|"copy"| f
    f --> m["multiply, and add<br/>to the total"]
    m -->|"next pair of tiles"| f
    m -->|"none left"| o["tile of the result<br/>32 x 32"]
```

A group of 512 threads makes each tile of the result. It copies a tile of each matrix into a small, fast memory of its own. There, each number is used 32 times, but only had to be fetched once. Many groups do this at the same time, and it's over 100 times faster than the CPU.

## When it isn't worth it

```
         size        CPU   with GPU
    64 x 64      0.02 ms    0.02 ms    1.0 times faster
   128 x 128     0.15 ms    0.15 ms    1.0 times faster
   256 x 256     1.48 ms    0.16 ms    9.1 times faster
   512 x 512    10.43 ms    0.78 ms   13.4 times faster
  1024 x 1024   86.40 ms    1.61 ms   53.8 times faster
  2048 x 2048  701.15 ms    8.23 ms   85.2 times faster
```

Sending work to the GPU and waiting for the answer takes about a tenth of a millisecond, however small the work is. By then, the CPU has finished multiplying two 128 × 128 matrices. So smaller ones are never sent, and the first two rows are the CPU both times. The same goes for everything in `names_gpt`.

These times include making room for the result, which the CPU does. That's why 1024 × 1024 is 54 times faster here, and not over 100.

## CPUs can do this too

Our CPU code is written to be easy to read. It uses one core, and ordinary instructions which work on a few numbers at a time.

Many newer CPUs also have special instructions for multiplying matrices, which work on whole tiles, much like the kernel above. Arm calls its version **SME**, and the M4 has it. Intel's is called **AMX**, in some of its server processors. Apple's Accelerate library uses whatever the Mac has. These are the times on the same M4 Max, with Accelerate kept to one thread:

| Size | Our CPU code | Accelerate, on the CPU | Our kernel, on the GPU |
| --- | --- | --- | --- |
| 128 × 128 | 0.10 ms | 0.003 ms | 0.13 ms |
| 512 × 512 | 7.8 ms | 0.15 ms | 0.19 ms |
| 1024 × 1024 | 63 ms | 1.3 ms | 0.57 ms |
| 2048 × 2048 | 512 ms | 9.8 ms | 3.5 ms |

That's about 50 times faster than ours, on the same CPU. For small matrices it beats the GPU easily, as there's nothing to send and no waiting. The GPU only pulls ahead for large ones, but those are what big networks are made of.

These are only for multiplying, without making room for the result, so they're a little shorter than the ones above. The library doesn't use these instructions yet ([#43](https://github.com/djthorpe/c-tensor/issues/43)).

## Sharing the memory

In many computers the GPU has its own memory, and everything has to be copied there and back. On a Mac with Apple silicon, both use the same memory. So `tensor_pool_create` asks Metal for memory which both can see, and nothing is ever copied between them.

Nothing else changes in a program. To compare the two, `tensor_use_gpu(false)` turns the GPU off, and `tensor_use_gpu(true)` turns it on again.

The results can differ in the last digit or so, because the numbers are added up in a different order. The program checks that both networks end up with the same loss.

## What limits it

- **The other 6%.** The GPU makes the multiplying almost disappear, but the CPU still does the rest: softmax, layernorm, adding and so on. If 6% of the time is left, it can never be more than about 17 times faster, however fast the GPU is. This is called **Amdahl's law**. Going further means moving those to the GPU too.
- **Waiting.** The CPU sends one matrix multiplication and waits for it before going on. If it knew everything that was coming, it could send it all at once ([#14](https://github.com/djthorpe/c-tensor/issues/14)).
- **Memory.** One step with the largest network here uses almost 2 GB, as every result is kept for going backwards.

The program exits with a failure if there's no GPU to use, or if the losses differ.
