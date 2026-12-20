# Normalising

## What it does

Brings numbers to a sensible size, whatever size they were before.

Every layer of a network multiplies its numbers by weights. After many layers, they can become enormous, or so small that nothing is left of them. **Normalising** puts them back to about the same size after each layer, so that the next one always gets numbers it can work with.

There are two operations for it. Both work on each row by itself:

| Operation | What it does to a row |
| --- | --- |
| `tensor_layernorm` | Shifts it, so that its mean is 0, and scales it, so that the numbers are about 1 away from that |
| `tensor_rmsnorm` | Only scales it, so that the numbers are about 1 in size |

## How to make it

In C, for your computer:

```bash
make norm
```

In JavaScript, with [Node](https://nodejs.org). The library is compiled to WebAssembly for this, which needs [Emscripten](../../README.md#webassembly):

```bash
make norm_node
```

Both print the same numbers. The programs are [main.c](main.c) and [main.js](main.js).

There's also a page where you can change the numbers, [index.html](index.html). To build it, run `make web`, then open `build/web/norm/index.html`.

## Two scales

Here are five days, measured in Celsius and in Fahrenheit. It's the same weather, but the numbers look very different:

```
temperatures
celsius           10      15      20      25      30
fahrenheit        50      59      68      77      86
```

To get from Celsius to Fahrenheit, you multiply by 1.8 and add 32. That's a scale and a shift, and `tensor_layernorm` takes both away. What's left is the same for the two: the middle day is average, and the last is the warmest by the same amount.

```
layernorm
celsius       -1.414  -0.707   0.000   0.707   1.414
fahrenheit    -1.414  -0.707   0.000   0.707   1.414
```

`tensor_rmsnorm` doesn't shift anything, so the 32 still makes a difference:

```
rmsnorm
celsius        0.471   0.707   0.943   1.179   1.414
fahrenheit     0.723   0.853   0.983   1.113   1.243
```

Miles and kilometres both start at 0, and only differ by a scale. For those, `tensor_rmsnorm` is enough:

```
runs
miles           5.00   10.00    5.00   15.00   10.00
kilometres      8.05   16.09    8.05   24.14   16.09

rmsnorm
miles          0.513   1.026   0.513   1.539   1.026
kilometres     0.513   1.026   0.513   1.539   1.026
```

## Many layers

Here 16 numbers go through 20 layers, and this is their typical size on the way. The weights are random, and only their size changes: about 0.4, or about 0.15.

```
after layer                 0          1          5         10         20
weights of 0.4           0.82       1.56      11.01     170.75    9407.82
weights of 0.15          0.82       0.58       0.08   0.009390   0.000028
0.4, layernorm           0.82       1.00       1.00       1.00       1.00
0.15, layernorm          0.82       1.00       1.00       1.00       1.00
0.4, rmsnorm             0.82       1.00       1.00       1.00       1.00
0.15, rmsnorm            0.82       1.00       1.00       1.00       1.00
```

With weights of 0.4, each layer makes the numbers about 1.6 times as large. That doesn't sound like much, but after 20 layers they're more than ten thousand times as large. With 0.15 each layer makes them smaller, until there's almost nothing left.

With either operation after each layer, the size is 1 all the way through, whatever the weights are.

<!-- notes -->

## How they're worked out

For `tensor_layernorm`, take Celsius:

1. The **mean** is the sum divided by how many there are: (10 + 15 + 20 + 25 + 30) / 5 = 20.
2. Take it away from each: −10, −5, 0, 5, 10.
3. The **variance** is the mean of their squares: (100 + 25 + 0 + 25 + 100) / 5 = 50. Its square root is the **standard deviation**, 7.07, which says how far the numbers typically are from the mean.
4. Divide by it: −1.414, −0.707, 0, 0.707, 1.414.

`tensor_rmsnorm` leaves out the first two steps. It divides by the **root mean square**: the square root of the mean of the squares. For Celsius that's √((100 + 225 + 400 + 625 + 900) / 5) = √450 = 21.2, so 10 becomes 0.471.

If all the numbers in a row are the same, the standard deviation is 0, and it isn't possible to divide by that. So a tiny number is added to the variance first. For `tensor_rmsnorm` you choose it, as `epsilon`, and here it's 0.00001.

## Why 1.6?

Each number which comes out of a layer is a sum of 16, each multiplied by a random weight. Some are above zero and some below, so they partly cancel out, and the sum is about √16 = 4 times as large as one of them, and not 16 times. With weights of 0.4, that's 4 × 0.4 = 1.6 for each layer, and with 0.15 it's 0.6.

Weights of 0.25, which is 1/√16, would keep the size the same. The layers in `nn.h` start like that, with 1/√in for `in` inputs: [optimisers](../optimisers/README.md#how-large-should-the-weights-be-at-the-start) compares it with other sizes. Choosing the size of the random weights like this is a good start, but training changes them, and then nothing keeps the size at 1.

## Why does the size matter?

- **Activations:** [sigmoid and tanh](../activations/README.md) are flat for large numbers, so hardly any gradient gets back through them.
- **Gradients:** they're multiplied by the same weights on their way back, so they grow or shrink from layer to layer too. With a learning rate that's right for one layer, another would jump around, or not learn at all.
- **Answers:** a network often ends by [turning scores into chances](../softmax/README.md). With very large scores, it's certain of one answer, whether that's right or not.

## A scale and a shift to learn

A size of 1 isn't always the best. After normalising, each column is usually multiplied by a number of its own, and for layernorm another is added. Both are trained, so the network can choose the size it wants, but it starts from a sensible one.

The operations here don't do that part. The layers `nn_layernorm` and `nn_rmsnorm` do: the first has a scale and a shift for each column, and the second only a scale.

## Which one?

GPT-2 uses layernorm. Most language models since then use rmsnorm, as it's less work, and they learn about as well with it. [evaluation](../evaluation/README.md) compares the two kinds of network.

Each row is normalised without looking at the others. So what comes out for one of them is the same, whichever others there are.

## What limits it

Normalising throws something away. After layernorm, nobody can tell a cold week from a hot one, only which of its days were warmer than the others. If that matters, the network has to get it from somewhere else.

That's one reason why it's often only used on a copy. The copy is normalised and goes through a layer, and the result is added to the original numbers, which are still all there. [names_attention](../names_attention/README.md) is built like that.

And a sensible size is only a good place to start from. The weights here are random, and nothing is learned. [xor](../xor/README.md) is the first network which learns its own.
