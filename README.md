# c-tensor

A small tensor library in C, written to learn how neural networks train.

- float32 tensors, up to 4 dimensions, allocated from memory pools; int32 tensors for labels.
- Views, which share values without copying them: `slice` and `reshape`.
- Operations: `add`, `sub`, `mul` (with broadcasting), `matmul`, `transpose`, `tanh`,
  `sigmoid`, `relu`, `softmax`, `layernorm`, `sum`, `mean`, `argmax`, `sample`, `gather`, `conv2d`, `maxpool2d`, and `mse` and
  `cross_entropy` losses.
- Reverse-mode autograd: each operation records its inputs; `tensor_backward`
  runs them in reverse with the chain rule.
- Running straight away, or [later from a list](examples/lazy/README.md), which needs much less memory, and less than half of the time with a GPU.
- Optimisers: gradient descent with `tensor_sgd`, `tensor_momentum` and `tensor_adam`.
- Against overfitting: `tensor_weight_decay` and `tensor_dropout`.
- Against steps which go too far: gradient clipping, with `tensor_clip_grad`.
- A small layer API (`tensor/nn.h`) for building networks from linear, convolution, embedding, recurrent (RNN and GRU), transformer and activation layers.
- Writing text with a small GPT, using `nn_generate`, which can [remember what it has read](examples/faster_writing/README.md).
- Running [GPT-2](examples/gpt2/README.md), with the weights OpenAI published, and [training it some more](examples/finetune/README.md), with or without LoRA.
- Teaching it to [answer questions](examples/instruct/README.md), and to [say when it doesn't know](examples/preference/README.md).
- Turning text into tokens and back, with byte-pair encoding (`tensor/bpe.h`). It can learn its own tokens, or load GPT-2's.
- The slowest operations on the [GPU of a Mac](examples/metal/README.md), with Metal.
- Saving and loading networks as [GGUF](examples/digits/README.md) files, the format llama.cpp uses (`tensor/gguf.h`).
- Storing a trained network in [16, 8 or 4 bits for each weight](examples/quantisation/README.md), with `nn_save_as`.

## Setup

You need git, make, CMake 3.20 or later, and a C compiler (clang or gcc). The `mnist`, `tokens`, `books_gpt`, `gpt2`, `finetune`, `instruct` and `preference` examples also use curl, to download their data.

On macOS, Apple's command line tools include git, make and clang. CMake comes from [Homebrew](https://brew.sh):

```bash
xcode-select --install
brew install cmake
```

On Debian (12 or later) or Ubuntu (22.04 or later):

```bash
sudo apt install git make cmake clang curl
```

Then clone the repository, build it and run the tests:

```bash
git clone https://github.com/djthorpe/c-tensor.git
cd c-tensor
make test
```

`make` runs CMake for you, and everything it builds goes in `build`. To choose the compiler, set `CC` on the first build (run `make clean` first to change it later):

```bash
CC=clang make test
```

The default build is optimised. For stepping through the code in a debugger, use `make BUILD_TYPE=Debug`.

On a Mac with Apple silicon, set `CTENSOR_METAL` to use the GPU. It works with every `make` command, and doesn't need Xcode:

```bash
make CTENSOR_METAL=ON test
```

To use CMake directly, without make (add `-D CTENSOR_METAL=ON` to the first line for the GPU):

```bash
cmake -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

## Running

```bash
make test   # build, and check the gradients and optimisers
make xor    # train a two-layer network to compute XOR
make xor_nn # the same, using the layer API
make iris   # classify real flowers by species, with cross-entropy
make mnist  # recognise handwritten digits (downloads 11 MB the first time)
make optimisers  # compare SGD, momentum and Adam
make overfitting # hold back overfitting with weight decay and dropout
make conv        # recognise digits with a convolutional network (about a minute)
make digits      # train a network once and save it, then load it and use it
make names       # learn from real names, then make up new ones
make names_rnn   # the same, with a recurrent network
make names_gru   # compare that with a GRU, which chooses what to remember
make names_attention # look back at every letter, with a tiny transformer
make names_gpt   # the same, as a small GPT built from layers
make CTENSOR_METAL=ON metal # compare the CPU with a Mac's GPU
make tokens      # learn to cut books into pieces of words (downloads 14 MB the first time)
make CTENSOR_METAL=ON books_gpt # train a GPT on books, then write with it (about 10 minutes the first time)
make CTENSOR_METAL=ON turns # have a conversation with the network trained on books
make CTENSOR_METAL=ON faster_writing # write the same text with and without remembering what's been read
make CTENSOR_METAL=ON lazy # train a GPT in less than a third of the memory, and half of the time, by planning ahead
make CTENSOR_METAL=ON quantisation # store the network trained on books in fewer bits
make CTENSOR_METAL=ON gpt2     # write with GPT-2, using the weights OpenAI published (downloads 330 MB the first time)
make CTENSOR_METAL=ON finetune # train GPT-2 some more on the books, then write with it (about half an hour the first time)
make CTENSOR_METAL=ON instruct # teach GPT-2 to answer questions, then ask it some (downloads another 13 MB the first time)
make CTENSOR_METAL=ON preference # show it which of two answers is better, so that it says when it doesn't know
```

The [examples](examples/README.md) are meant to be read in order.

## Notes

A *tensor* is a multi-dimensional array (the "shape") of numbers, with a defined set of operations
for manipulating them. They aren't specific to machine learning, but are the fundamental building blocks
for implementation.

*Machine Learning* uses tensors to represent data, model parameters, and intermediate computations. There
are two phases to any network of tensor operations:

- *Inference* is computing the output of the network given input data, through a network of tensor operations.
- *Training* is updating the model parameters based on the difference between the predicted output and the true labels, typically using backpropagation and gradient descent, based on the error (or "loss") of the inference given the
current set of weights (or "parameters") and the expected output (or "labels").

In this repository, there are also several layers of implementation:

- The representation of the tensor itself, including its shape, data, and gradient.
- The implementation of tensor operations, including their forward and backward passes for autograd.
- One or more "kernels" that perform the actual arithmetic on the underlying data buffers, potentially optimized for different hardware backends.
- The higher-level abstractions, such as layers and networks, built on top of the basic tensor operations and kernels.

There are many examples (in some sort of order) that demonstrate how to use the library for different tasks, from simple XOR problems with four input combinations to real-world - and large - datasets. Each takes a *set of training data* and optionally a *set of test data*, and shows how to define the network, run inference, and perform training, so that you can generally and hopefully precisely predict an output given a set of input data, beyond the training set.

Later, using this basis for predicting the next element in a sequence or the next value in a dataset becomes possible, demonstrating the power and flexibility of neural networks built on top of the tensor library.

The first example is basically a "hello, world" of Neural Networks: given four "states" (two binary inputs), how can
you predict the output which corresponds to the XOR binary operation? Using math-only, it's not possible to do direct math
of the two inputs to produce the output. So, you have to provide a "hidden layer" in between, which
provides a non-linear transformation that allows the network to learn the XOR function.

As things get progressively more complex, the examples illustrate how to build deeper networks, handle larger datasets, and leverage the various layers of implementation provided by the library. This includes using a GPU for accelerated computation. At some point, it's not possible to do this on your own computer (even with a GPU) and the scale of the "state of the art" will become more apparent.

For additional notes, check each example's README file, which are all indexed in the [examples](examples/README.md) directory. If you find mistakes, please file an issue (or send a pull request) and I'll update.

## Layout

- `include/tensor/` — public API.
- `src/tensor/ops.c` — each operation's forward and backward step, side by side.
- `src/tensor/autograd.c` — orders the graph and runs backprop.
- `src/tensor/lazy.c` — runs operations later, from a list, plans the memory for them, and sends them to the GPU together.
- `src/nn/nn.c` — the layer API, built only on the public tensor functions.
- `src/gguf/gguf.c` — reads and writes GGUF files.
- `src/text/` — turns text into tokens, and knows the letters and numbers of every language.
- `src/kernel/` — the arithmetic, on plain float buffers, with a folder for each kind of hardware:
  - `src/kernel/cpu/` — everything, in plain C.
  - `src/kernel/metal/` — most of the operations, for a Mac's GPU: the kernels, and the code which runs them.
- `tests/` — the tests, including a comparison of backprop with finite differences.
- `examples/` — contains various example projects demonstrating the use of the library for different tasks.
