# XOR

Trains a two-layer network to compute XOR.

| x₁ | x₂ | XOR |
|----|----|-----|
| 0  | 0  | 0   |
| 0  | 1  | 1   |
| 1  | 0  | 1   |
| 1  | 1  | 0   |

No single straight line separates the 1s from the 0s, so one layer can't learn it. A hidden layer can.

```bash
make xor
```

## The network

Two inputs, four hidden units, one output. Every input connects to every hidden unit, and every hidden unit to the output.

```mermaid
flowchart LR
    x1((x₁)) --> h1((h₁)) & h2((h₂)) & h3((h₃)) & h4((h₄))
    x2((x₂)) --> h1 & h2 & h3 & h4
    h1 & h2 & h3 & h4 --> y((y))
```

- Each hidden unit: `h = tanh(w·x + b)`, with weights `W1 [2,4]` and biases `b1 [4]`.
- The output: `y = sigmoid(w·h + b)`, with weights `W2 [4,1]` and bias `b2 [1]`. Sigmoid keeps it between 0 and 1.
- That's 17 parameters in all.

## The computation graph

All four examples go through at once, as the rows of `x`. Each box is one tensor operation. Shapes are in brackets. Parameters are the rounded boxes.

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

The loss is the mean squared error: `mean((y − target)²)`.

## One training step

1. **Forward.** Run the graph top to bottom. Each operation stores its result and remembers its inputs.
2. **Backward.** `tensor_backward(loss)` walks the graph bottom to top. Each operation turns the gradient of its output into gradients of its inputs (the chain rule). At the end, every parameter's `grad` holds d(loss)/d(parameter).
3. **Update.** `tensor_sgd` moves each parameter a small step against its gradient: `p -= 1.0 × grad`.

The step's tensors are in a pool that is reset each time. The parameters, `x` and `target` are in a second pool that lasts the whole run.

## Gradients through each operation

What backward does at each box, where `g` is the gradient arriving from below:

| Operation | Gradient to inputs |
|---|---|
| `mean` of N values | each input gets `g / N` |
| `mul` d × d | d is used twice, so it gets `2 · d · g` |
| `sub` y − target | y gets `g` (target is a constant, so it gets nothing) |
| `sigmoid` | `y · (1 − y) · g` |
| `add` with a broadcast bias | the input gets `g`; the bias gets `g` summed over the 4 rows |
| `matmul` A × B | A gets `g × Bᵀ`, B gets `Aᵀ × g` |
| `tanh` | `(1 − h²) · g` |

`x` and `target` are constants, so the gradient stops there. Only the four parameters are updated.
