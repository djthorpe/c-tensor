# Running operations later

In the other examples, each operation runs as soon as it's called. Here they're only written down, in a list. Nothing is worked out until the list is complete. This is called **lazy** running, and running straight away is called **eager**.

The numbers come out exactly the same. So why wait? Because a program which can see the whole list can plan ahead. This example uses that to train a GPT in less than a third of the memory.

```bash
make CTENSOR_METAL=ON lazy
```

It takes a few seconds with a Mac's GPU, or about a minute without. This is one step of training a network the size of [books_gpt](../books_gpt/README.md), in three ways:

```
  operations run          memory      time       loss
  straight away           818 MB     61 ms  8.4521542
  from a list             818 MB     58 ms  8.4521542
  ... and reusing memory  240 MB     59 ms  8.4521542
```

## Where does the memory go?

The network has 5.3 million parameters. Together with their gradients and [Adam's](../optimisers/README.md#the-three-updates) averages, they take about 80 MB. But a step of training needs 818 MB more, for the **results in between**: every operation makes a new tensor, with room for its values, and for its gradients.

When operations run straight away, all of them have to be kept until the end of the step. The program can't tell whether something later will need them.

Most of them are only needed for a moment.

## Making a list

In a lazy pool, an operation returns a tensor which has a shape, but no values yet:

```c
tensor_pool_lazy(pool, TENSOR_LAZY_LIST);
tensor_t *loss = ...; // only written down
tensor_backward(loss); // runs everything, forwards and then backwards
```

The rest of a training program stays the same. `tensor_backward` is the natural place to run the list, as by then the whole step is known. To use a network without training it, `tensor_run` runs the list forwards only.

Mistakes in the shapes are still found by the line which makes them, as the shapes are known from the start.

A list doesn't save anything by itself, as the second row above shows. The same work is done, in the same order. But now there's something to plan with.

## Using memory again

The example prints the list for a network with two small layers. Each result is 4 rows of 3 numbers, with 4 bytes for each number, so it needs 48 bytes. `TENSOR_LAZY_REUSE` turns on the planning:

```
Forwards only:

   1  matmul [4,2] [2,3] -> [4,3]   values in bytes 0-47
   2  add 1 [3] -> [4,3]            values in bytes 48-95
   3  relu 2 -> [4,3]               values in bytes 0-47
   4  matmul 3 [3,3] -> [4,3]       values in bytes 48-95
      96 bytes in total
```

Line 2 reads "add the result of line 1 to a tensor of shape [3], which gives a [4,3]".

Once line 2 has run, nothing needs the result of line 1 again. So line 3 writes over it, in bytes 0 to 47. Then line 4 writes over the result of line 2. Four results fit into the space of two, and it would still be two if there were a hundred layers like these.

A result can't write over its own inputs, as they're still being read. That's why one place isn't enough.

## Training needs more

Going backwards, many of the results are needed a second time. For example, the gradient for the weights of a `matmul` is worked out from the values which went into it. And now there are gradients to make room for too:

```
Forwards and backwards:

   1  matmul [4,2] [2,3] -> [4,3]   values in bytes 0-47
   2  add 1 [3] -> [4,3]            values in bytes 48-95
   3  relu 2 -> [4,3]               values in bytes 0-47
   4  matmul 3 [3,3] -> [4,3]       values in bytes 96-143
   5  mean 4 -> []                  values in bytes 192-195
   6  backwards from 5: mean        gradients in bytes 196-199
   7  backwards from 4: matmul      gradients in bytes 96-143
   8  backwards from 3: relu        gradients in bytes 144-191
   9  backwards from 2: add         gradients in bytes 0-47
  10  backwards from 1: matmul      gradients in bytes 48-95
      200 bytes in total
```

The bytes on the last five lines hold the gradients of the result which that line starts from.

Line 4 can't write over the result of line 2 this time, because `relu` needs it on line 8: the gradient only passes through where the value was above zero. But nothing needs the values of line 4 again, so its own gradients go in the same place.

Without planning, this would take 392 bytes.

## How it's planned

1. **Count the steps:** one for each operation forwards, then one for each backwards.
2. **Find the first and last step which needs each result.** The same for its gradients. This is called its **lifetime**.
3. **Find a place for each,** starting with the largest. Two can have the same place if their lifetimes don't overlap. The small ones go last, as they can fit into the gaps.

The code is in [lazy.c](../../src/tensor/lazy.c).

It isn't always the smallest plan possible. Finding that is a hard puzzle, and starting with the largest comes close in practice.

## Only what you ask for is kept

Afterwards, most of the results have been written over. The loss is kept, as that's what was run. To read anything else, ask for it first:

```c
tensor_keep(logits);
tensor_backward(loss);
```

Without that, `tensor_data(logits)` returns `NULL`, rather than numbers which belong to something else.

The most dangerous mistake in a planner is to let go of something too early. The program wouldn't crash, it would just learn badly. So there's a switch to look for that, `TENSOR_LAZY_CHECK`. It fills memory with "not a number" after its last use, and one late read is enough to spread that all the way to the loss. The tests use it.

## Other libraries

| | When does it run? |
| --- | --- |
| **PyTorch** | Straight away, unless you ask for the whole network to be compiled |
| **ggml** (llama.cpp and whisper.cpp) | Always from a list, which you build and then run |
| **MLX** (Apple) | From a list, by itself, as soon as you read a result |

This library does it like ggml, but only if you ask. Running straight away is easier to follow, and to debug: you can print any result on the next line.

## What limits it

- **It isn't faster.** The same operations run, one at a time, and each still waits for the GPU. With a list, they could be sent all together ([#14](https://github.com/djthorpe/c-tensor/issues/14)).
- **Writing text doesn't use it.** `nn_generate` always runs straight away, because it copies what it [remembers](../faster_writing/README.md) while the network runs. It only needs a few megabytes.
- **The list is planned again for every step,** though it's the same each time. For this network that takes no time worth measuring.

The program exits with a failure unless all three losses are exactly the same.
