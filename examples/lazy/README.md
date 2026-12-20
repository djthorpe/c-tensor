# Running operations later

In the other examples, each operation runs as soon as it's called. Here they're only written down, in a list. Nothing is worked out until the list is complete. This is called **lazy** running, and running straight away is called **eager**.

So why wait? Because a program which can see the whole list can plan ahead. This example uses that to train a GPT in less than a third of the memory, and in less than half of the time.

`tensor_backward` runs the list while training. There are two more operations for it:

| Operation | What it does |
| --- | --- |
| `tensor_run` | Runs the list forwards only, to use a network without training it |
| `tensor_keep` | Keeps a result which would be written over otherwise |

```bash
make CTENSOR_METAL=ON lazy
```

It takes a few seconds with a Mac's GPU, or about a minute without. This is one step of training a network the size of [books_gpt](../books_gpt/README.md), on an M4 Max. Each row does what the row before did, and one more thing:

```
  operations run           memory      time       loss
  straight away            818 MB     61 ms  8.4521542
  from a list              818 MB     61 ms  8.4521542
  ... and reusing memory   240 MB     61 ms  8.4521542
  ... and sent in batches  240 MB     27 ms  8.4521580
```

The last row needs a GPU, so it's left out without one.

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

## Sending it all at once

The third row uses much less memory, but takes just as long. The same operations run, and the program waits for the GPU after each one:

```mermaid
sequenceDiagram
    participant CPU
    participant GPU
    CPU->>GPU: multiply
    GPU-->>CPU: done
    CPU->>GPU: softmax
    GPU-->>CPU: done
    CPU->>GPU: multiply
    GPU-->>CPU: done
```

Each wait costs [about a tenth of a millisecond](../metal/README.md#when-it-isnt-worth-it), and there are more than a hundred in a step. That's also why the simple operations, such as adding, stay on the CPU: they'd be done before the answer came back.

But the CPU doesn't need the answers in between. With `TENSOR_LAZY_BATCH`, it sends one operation after another without waiting. This is called a **batch**. It has nothing to do with a batch of examples to learn from, though it's the same word.

```mermaid
sequenceDiagram
    participant CPU
    participant GPU
    CPU->>GPU: multiply, add, softmax, multiply, ...
    GPU-->>CPU: done
```

The GPU runs them in order, so each can use the result of the one before. This saves time twice. There's far less waiting, and the simple operations are worth sending too.

A few operations only have code for the CPU, such as looking up the row for each token. The CPU has to wait before it does one of those, as the GPU may still be working on the numbers it needs. In a GPT, that's only at the start and the end.

The loss is slightly different in the last row. More of the sums are done by the GPU, which adds numbers up in a different order, and so [rounds differently](../metal/README.md#sharing-the-memory).

### Small networks too

On its own, an operation in a small network isn't worth sending to the GPU. Together, they are. These are times for one step forwards and backwards, for GPTs with two blocks and 27 different tokens:

| Width | Tokens in a step | One at a time | In batches |
| --- | --- | --- | --- |
| 32 | 256 | 1.6 ms | 0.9 ms |
| 64 | 512 | 6.2 ms | 1.0 ms |

Even the smallest batch takes over half a millisecond. A list with fewer than about 4 million multiplications is quicker on the CPU, so it stays there. So does one which would have to wait too often in the middle.

## Only what you ask for is kept

Afterwards, most of the results have been written over. The one you can always read is the result you gave to `tensor_backward` or `tensor_run`, which here is the loss. To read any other, ask for it to be kept before running the list:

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

- **Some of the work is still on the CPU.** It picks which numbers to [drop](../overfitting/README.md#dropout), and changes the weights at the end. The GPU waits while it does.
- **Writing text doesn't use it.** `nn_generate` always runs straight away, because it copies what it [remembers](../faster_writing/README.md) while the network runs. It only needs a few megabytes.
- **The list is planned again for every step,** though it's the same each time. For this network that takes no time worth measuring.
- **The trained network is as large as before.** This saves memory for the results in between, not for the weights, which still take 32 bits each. [quantisation](../quantisation/README.md) stores them in fewer.

The program exits with a failure unless the first three losses are exactly the same, and the last is within 0.001 of them.
