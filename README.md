# c-tensor

A small tensor library in C, written to learn how neural networks train:
tensors, gradients and backpropagation.

- float32 tensors, up to 4 dimensions, allocated from memory pools; int32 tensors for labels.
- Operations: `add`, `sub`, `mul` (with broadcasting), `matmul`, `tanh`,
  `sigmoid`, `relu`, `softmax`, `sum`, `mean`, `argmax`, and `mse` and
  `cross_entropy` losses.
- Reverse-mode autograd: each operation records its inputs; `tensor_backward`
  runs them in reverse with the chain rule.
- Gradient descent with `tensor_sgd`.
- A small layer API (`tensor/nn.h`) for building networks from linear and activation layers.

```bash
make test   # build, and check every gradient against a numerical estimate
make xor    # train a two-layer network to compute XOR
make xor_nn # the same, using the layer API
make iris   # classify real flowers by species, with cross-entropy
```

The [examples](examples/README.md) are meant to be read in order.

## Layout

- `include/tensor/` — public API.
- `src/tensor/ops.c` — each operation's forward and backward step, side by side.
- `src/tensor/autograd.c` — orders the graph and runs backprop.
- `src/nn/nn.c` — the layer API, built only on the public tensor functions.
- `src/cpu/kernels.c` — all the arithmetic, on plain float buffers. Another
  backend (a GPU) would supply its own versions of these.
- `tests/gradcheck.c` — compares backprop with finite differences.
- `examples/xor/` — training loop, with the network written out by hand.
- `examples/xor_nn/` — the same with layers.
- `examples/iris/` — classification of a real dataset, with a test set.
