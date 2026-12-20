# XOR

## What it does

Trains a two-layer network to compute XOR. It's the first network here: two layers, each with an [activation](../activations/README.md) after it.

| x₁ | x₂ | XOR |
|----|----|-----|
| 0  | 0  | 0   |
| 0  | 1  | 1   |
| 1  | 0  | 1   |
| 1  | 1  | 0   |

No single straight line separates the 1s from the 0s, so one layer can't learn it. A hidden layer can.

## How to make it

In C, for your computer:

```bash
make xor
```

In JavaScript, with [Node](https://nodejs.org). The library is compiled to WebAssembly for this, which needs [Emscripten](../../README.md#webassembly):

```bash
make xor_node
```

Both print the same numbers. The C program is [main.c](main.c). In JavaScript, the network is in [xor.js](xor.js), with the same calls to the library, and [main.js](main.js) trains it.

There's also a page where you can watch it learn, [index.html](index.html). To build it, run `make web`, then open `build/web/xor/index.html`.

## The network

The example here writes out the tensor network by hand, showing the connections between inputs, hidden units, and the output: Two inputs, four hidden units, one output. Every input connects to every hidden unit, and every hidden unit to the output.

```mermaid
flowchart LR
    x1((x₁)) --> h1((h₁)) & h2((h₂)) & h3((h₃)) & h4((h₄))
    x2((x₂)) --> h1 & h2 & h3 & h4
    h1 & h2 & h3 & h4 --> y((y))
```

- Each hidden unit: `h = tanh(w·x + b)`, with weights `W1 [2,4]` and biases `b1 [4]`.
- The output: `y = sigmoid(w·h + b)`, with weights `W2 [4,1]` and bias `b2 [1]`. Sigmoid keeps it between 0 and 1.
- That's 17 weights ("parameters") in all.

**Weights** are what the inputs are multiplied by, and a **bias** is added afterwards, as in [line](../line/README.md). A **hidden unit** is a number in between, which is neither an input nor the answer. `tanh` and `sigmoid` are [activations](../activations/README.md), which let the network do more than draw straight lines.

## Training

The network starts with random weights, and takes 5,000 steps. The loss is how wrong the answers are, so it should fall:

```bash
step     0  loss 0.279146
step   500  loss 0.002207
step  1000  loss 0.000782
step  1500  loss 0.000448
step  2000  loss 0.000306
step  2500  loss 0.000230
step  3000  loss 0.000182
step  3500  loss 0.000150
step  4000  loss 0.000127
step  4500  loss 0.000110
step  5000  loss 0.000097
```

Its answers after that:

```bash
0 xor 0 = 0.010  (want 0)
0 xor 1 = 0.992  (want 1)
1 xor 0 = 0.990  (want 1)
1 xor 1 = 0.011  (want 0)
```

The random weights come from a seed, and how many hidden units there are matters too. With 100 different seeds, and 5,000 steps for each:

| Hidden units | Learned all four answers |
| ---: | ---: |
| 1 | 0 of 100 |
| 2 | 64 of 100 |
| 4 | 99 of 100 |
| 8 | 100 of 100 |

One hidden unit can't do it, as it only draws one straight line. Two are enough, but from some starting weights they get stuck. More units make that less likely. With four, seed 6 is the one that fails.

### Without the biases

For the inputs 0 and 0, every weight is multiplied by zero, whatever it is. Without biases, the hidden units are all 0 too, and so is the number that goes into the sigmoid. That makes it say 0.5, however long it trains. These are the answers with the same seed, and no biases:

| x₁ | x₂ | It should say | It says |
| --- | --- | ---: | ---: |
| 0 | 0 | 0 | 0.500 |
| 0 | 1 | 1 | 0.987 |
| 1 | 0 | 1 | 0.986 |
| 1 | 1 | 0 | 0.014 |

It was the same for all 100 seeds: exactly 0.5 for the first, and the other three learned. There's a box in the demo to turn the biases off.

<!-- notes -->

## The computation graph

All four presented pairs of inputs to expected output pairs go through at once, as the rows of `x`. Each box is one tensor operation. Shapes are in brackets. Parameters are the rounded boxes.

```mermaid
flowchart TD
    x["x [4,2]"] --> mm1["matmul [4,4]"]
    W1(["W1 [2,4]"]) --> mm1
    mm1 --> add1["add [4,4]"]
    b1(["b1 [4]"]) -- broadcast to each row --> add1
    add1 --> tanh["tanh [4,4]"]
    tanh --> mm2["matmul [4,1]"]
    W2(["W2 [4,1]"]) --> mm2
    mm2 --> add2["add [4,1]"]
    b2(["b2 [1]"]) -- broadcast to each row --> add2
    add2 --> sig["sigmoid: y [4,1]"]
    sig --> sub["sub [4,1]"]
    t["target [4,1]"] --> sub
    sub -- "d" --> sq["mul d × d [4,1]"]
    sq --> mean["mean: loss [ ]"]
```

The "loss" is the mean squared error: `mean((y − target)²)` and is used in the backward pass to compute gradients for all parameters.

## One training step

1. **Forward.** Run the graph top to bottom. Each operation stores its result and remembers its inputs.
2. **Backward.** `tensor_backward(loss)` walks the graph bottom to top. Each operation turns the gradient of its output into gradients of its inputs (the chain rule). At the end, every parameter's `grad` holds d(loss)/d(parameter).
3. **Update.** `tensor_sgd` moves each parameter a small step against its gradient: `p -= 1.0 × grad`.

The step's tensors are in a memory pool that is reset each time. The parameters, `x` and `target` are in a second pool that lasts the whole run.

## Gradients through each operation

Gradients are computed during the backward pass, flowing from the loss back through each operation to the inputs and parameters, to determine the rate of change of the loss with respect to each parameter.

Tensor libraries often automatically compute these gradients for you ("autograd"), so you don't have to manually implement the backward pass for each operation. What backward does at each box, where `g` is the gradient arriving from below:

| Operation | Gradient to inputs |
| --- | --- |
| `mean` of N values | each input gets `g / N` |
| `mul` d × d | d is used twice, so it gets `2 · d · g` |
| `sub` y − target | y gets `g` (target is a constant, so it gets nothing) |
| `sigmoid` | `y · (1 − y) · g` |
| `add` with a broadcast bias | the input gets `g`; the bias gets `g` summed over the 4 rows |
| `matmul` A × B | A gets `g × Bᵀ`, B gets `Aᵀ × g` |
| `tanh` | `(1 − h²) · g` |

`x` and `target` are constants, so the gradient stops there. Only the four parameters are updated.

## What limits it

Every weight is created, used and updated by hand. That's a good way to see what happens, but it's a lot to write for two layers, and easy to get wrong with more. A library can look after the weights instead, as in [xor_nn](../xor_nn/README.md).
