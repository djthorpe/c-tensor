# c-tensor

A small tensor library in C, written to learn how neural networks train:
tensors, gradients and backpropagation.

- float32 tensors, up to 4 dimensions, allocated from memory pools.
- Operations: `add`, `sub`, `mul` (with broadcasting), `matmul`, `tanh`,
  `sigmoid`, `relu`, `sum`, `mean`.
- Reverse-mode autograd: each operation records its inputs; `tensor_backward`
  runs them in reverse with the chain rule.
- Gradient descent with `tensor_sgd`.

```bash
make test   # build, and check every gradient against a numerical estimate
make xor    # train a two-layer network to compute XOR
```

## Layout

- `include/tensor/` — public API.
- `src/tensor/ops.c` — each operation's forward and backward step, side by side.
- `src/tensor/autograd.c` — orders the graph and runs backprop.
- `src/cpu/kernels.c` — all the arithmetic, on plain float buffers. Another
  backend (a GPU) would supply its own versions of these.
- `tests/gradcheck.c` — compares backprop with finite differences.
- `examples/xor/` — training loop.
