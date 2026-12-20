---
title: Getting started
---

You need git, make, CMake 3.20 or later, and a C compiler (clang or gcc).

```bash
git clone https://github.com/djthorpe/c-tensor.git
cd c-tensor
make test
```

Then train a network, to compute [XOR](/examples/xor):

```bash
make xor
```

If tensors are new to you, start with the [first example](/examples/tensors), which explains them.
