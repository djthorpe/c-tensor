# Activations

## What it does

Shows what goes between the layers of a network, so that it can do more than draw straight lines.

A layer multiplies by weights and adds a bias, which gives a straight line. Putting one after another only gives another straight line. An **activation** is a curve, or a line with a corner in it. Each number that comes out of a layer goes through it before the next layer, and then the whole network can bend.

There are five operations for it:

| Operation | What it does to a number |
| --- | --- |
| `tensor_sigmoid` | Squeezes it to between 0 and 1, along a curve like an S |
| `tensor_tanh` | The same, but between −1 and 1 |
| `tensor_relu` | Turns anything below 0 into 0, and leaves the rest alone |
| `tensor_gelu` | Like `tensor_relu`, with a smooth curve in place of the corner |
| `tensor_silu` | Nearly the same as `tensor_gelu`, and simpler to work out |

## How to make it

In C, for your computer:

```bash
make activations
```

In JavaScript, with [Node](https://nodejs.org). The library is compiled to WebAssembly for this, which needs [Emscripten](../../README.md#webassembly):

```bash
make activations_node
```

Both print the same numbers. The programs are [main.c](main.c) and [main.js](main.js).

There's also a page where you can see the curves, and move them, [index.html](index.html). To build it, run `make web`, then open `build/web/activations/index.html`.

## The curves

Here's what each of them makes of seven numbers. Below it is the **slope** of the curve at that place: how much the result changes when the number does.

```
          -10.000  -2.000  -1.000   0.000   1.000   2.000  10.000
sigmoid     0.000   0.119   0.269   0.500   0.731   0.881   1.000
  slope     0.000   0.105   0.197   0.250   0.197   0.105   0.000
tanh       -1.000  -0.964  -0.762   0.000   0.762   0.964   1.000
  slope     0.000   0.071   0.420   1.000   0.420   0.071   0.000
relu        0.000   0.000   0.000   0.000   1.000   2.000  10.000
  slope     0.000   0.000   0.000   0.000   1.000   1.000   1.000
gelu        0.000  -0.045  -0.159   0.000   0.841   1.955  10.000
  slope     0.000  -0.086  -0.083   0.500   1.083   1.086   1.000
silu        0.000  -0.238  -0.269   0.000   0.731   1.762  10.000
  slope     0.000  -0.091   0.072   0.500   0.928   1.091   1.000
```

`sigmoid` and `tanh` hardly change past 2 or so, however large the number gets. `relu`, `gelu` and `silu` let large numbers through as they are.

## A line which bends

In [line](../line/README.md), a plant grew by half a centimetre each week. Now it's moved into the sun in week 3, and grows by one and a half. No straight line fits that. Two of them do, with a `relu` in the second:

```
line   = week × 0.5 + 2
sun    = relu(week − 3)
height = line + sun
```

Until week 3, `week − 3` is below 0, so `relu` makes it 0 and the sun adds nothing. After that, it adds 1 cm more each week:

```
week        0.000   1.000   2.000   3.000   4.000   5.000   6.000
line        2.000   2.500   3.000   3.500   4.000   4.500   5.000
sun         0.000   0.000   0.000   0.000   1.000   2.000   3.000
height      2.000   2.500   3.000   3.500   5.000   6.500   8.000
```

The −3 is a bias, and it says where the line bends. One `relu` gives one bend, and with enough of them the line can follow any curve, in short straight pieces. That's what a network does with its hidden units. The weights and biases are written by hand here. A network learns them.

<!-- notes -->

## How they're worked out

`e` is about 2.718. The slope is what `tensor_backward` multiplies by, as one more arrow in the [chain rule](../line/README.md#the-gradients). `y` is the result:

| Activation | Result | Slope |
| --- | --- | --- |
| `sigmoid` | `1 / (1 + e⁻ˣ)` | `y × (1 − y)` |
| `tanh` | `(eˣ − e⁻ˣ) / (eˣ + e⁻ˣ)` | `1 − y²` |
| `relu` | `x`, or 0 if that's larger | 1 above 0, and 0 below |
| `gelu` | `x` times the chance that a random number is less than `x` | A curve from 0 to 1, which goes a little past both |
| `silu` | `x × sigmoid(x)` | The same kind of curve |

The random number for `gelu` is from a bell curve, with most of them near 0. The library uses a formula with `tanh` which comes very close to it, as GPT-2 does.

## Where it's flat

A weight learns from its gradient, and that has been multiplied by the slope of each activation on its way back from the loss. Where the curve is flat, the slope is nearly 0, and so is the gradient. The weight hardly moves, even if the answer is very wrong.

- **`sigmoid`:** the slope is never more than 0.25. After going back through ten of them, a gradient is multiplied by 0.25¹⁰ at most, which is about a millionth. These are called **vanishing gradients**, and [optimisers](../optimisers/README.md) has a network which suffers from them.
- **`tanh`:** the slope reaches 1 in the middle, so it's better, but it's just as flat on both sides.
- **`relu`:** the slope is exactly 1 for everything above 0, so gradients go back through many layers at full size. Below 0 it's exactly 0. If a hidden unit is below 0 for every input, it learns nothing at all.
- **`gelu` and `silu`:** they still have some slope a little below 0, so a unit there can find its way back.

In the demo, the flat parts are shaded. A larger weight makes the curve steeper in the middle, and flat for more of the inputs. The bias moves it left and right.

## Which one to use?

| Activation | Used for | Examples |
| --- | --- | --- |
| `sigmoid` | An answer between no and yes, or a gate which opens and closes | [xor](../xor/README.md), [names_gru](../names_gru/README.md) |
| `tanh` | Small networks, and those with a memory, as it keeps numbers from growing | [names](../names/README.md), [names_rnn](../names_rnn/README.md) |
| `relu` | Networks with more layers. It's also the quickest | [mnist](../mnist/README.md), [conv](../conv/README.md) |
| `gelu` | Language models such as GPT-2 | [gpt2](../gpt2/README.md#gelu) |
| `silu` | Most language models since then | [evaluation](../evaluation/README.md) |

## What limits it

An activation has nothing to learn. It only gives the weights and biases around it something to work with, and here those were chosen by hand, by looking at the plant. That works for one bend. For a problem with more inputs, or one where nobody can see where the bends should be, the network has to find them by itself. [xor](../xor/README.md) is the smallest problem where it does. Before that, [norm](../norm/README.md) shows how to keep the numbers out of the flat parts of these curves, however many layers they go through.
