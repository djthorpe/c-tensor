# Tensors and Machine Learning in C and JavaScript

A small tensor library in C, for training neural networks and running them. It comes with examples to learn from, which all run on your own computer.

- **Tensors:** float32, up to 4 dimensions, allocated from memory pools. int32 for labels and tokens.
- **Operations:** arithmetic with broadcasting, matrix multiplication, convolution, activations, normalisation, and views which share values without copying them.
- **Autograd:** gradients, worked out from the result back to the weights with the chain rule.
- **Lazy running:** operations can be planned first and run later, in much less memory.
- **Losses:** mean squared error, cross-entropy, and direct preference optimisation (DPO).
- **Optimisers:** gradient descent, momentum and Adam, with weight decay, dropout and gradient clipping.
- **Layers:** linear, convolution, embedding, RNN, GRU and transformer, to build networks from (`tensor/nn.h`). A transformer can be like GPT-2's, or like those in newer networks: rotary positions, RMSNorm, a gate, and shared heads.
- **LoRA:** fine-tuning a network by training a few extra numbers.
- **Text generation:** with a KV cache, temperature, top-k, top-p and a repeat penalty.
- **Grammars:** rules for what a network may write, such as valid JSON (`tensor/grammar.h`).
- **Tokenizer:** byte-pair encoding, which learns its own tokens or loads the ones from GPT-2 and SmolLM2 (`tensor/bpe.h`).
- **Files:** saving and loading GGUF, the format llama.cpp uses (`tensor/gguf.h`).
- **Quantisation:** weights in 16, 8 or 4 bits.
- **GPU:** the slowest operations on a Mac, with Metal.

The [examples](examples/README.md) show each of these, from a network which learns XOR to fine-tuning GPT-2. The examples
and other materials for learning are published on [ctensor.mutablelogic.com](https://ctensor.mutablelogic.com).

## What's a tensor?

A *tensor* is an array of numbers with any number of dimensions. The sizes of those dimensions are its *shape*. In mathematics, a **scalar** is a 0-dimensional tensor, a **vector** is a 1-dimensional tensor, a **matrix** is a 2-dimensional tensor.

Tensor libraries provide a defined set of **operations** for manipulating tensors. They aren't specific to machine learning, but are the fundamental building blocks
for implementation.

*Machine Learning* uses tensors to represent data, model parameters, and intermediate computations. There
are two phases to any network of tensor operations:

- *Inference* is computing the output of the network given input data, through a network of tensor operations.
- *Training* is comparing the output with the right answer, and adjusting the weights of the network to bring it closer.

In this repository, there are also several layers of implementation:

- The representation of the tensor itself, including its shape, data, and gradient.
- The implementation of tensor operations, including their forward and backward passes for autograd.
- One or more "kernels" that perform the actual arithmetic on the underlying data buffers, potentially optimised for different hardware backends.
- The higher-level abstractions, such as layers and networks, built on top of the basic tensor operations and kernels.

There are many examples (in some sort of order) that demonstrate how to use the library for different tasks, from simple XOR problems with four input combinations to real-world - and large - datasets. Each takes a *set of training data* and optionally a *set of test data*, and shows how to define the network, run inference, and perform training, so that you can generally and hopefully precisely predict an output given a set of input data, beyond the training set.

Later, using this basis for predicting the next element in a sequence or the next value in a dataset becomes possible, demonstrating the power and flexibility of neural networks built on top of the tensor library.

The [first examples](examples/tensors/README.md) show what can be done with tensors, and the [smallest network](examples/line/README.md). After those, [xor](examples/xor/README.md) is basically a "hello, world" of Neural Networks: given four "states" (two binary inputs), how can
you predict the output which corresponds to the XOR binary operation? One layer can't do it, because no straight line
separates the 1s from the 0s. A "hidden layer" in between, with a function which isn't a straight line, can.

As things get progressively more complex, the examples illustrate how to build deeper networks, handle larger datasets, and leverage the various layers of implementation provided by the library. This includes using a GPU for accelerated computation. The largest networks need far more than one computer, and the later examples show why.

If you find mistakes, please file an issue (or send a pull request) and I'll update.

## Setup

You need git, make, CMake 3.20 or later, and a C compiler (clang or gcc). The `mnist`, `tokens`, `books_gpt`, `gpt2`, `sampling`, `finetune`, `instruct`, `preference`, `search`, `grammar`, `tools` and `evaluation` examples also use curl, to download their data.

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

## Using the Library

To use it in a program of your own, install it. This copies the library and its headers to `/usr/local`:

```bash
make
sudo make install
```

Set `PREFIX` to put it somewhere else, which may not need `sudo`. On a Mac, `CTENSOR_METAL` adds the GPU:

```bash
make CTENSOR_METAL=ON PREFIX=$HOME/.local install
```

Then `pkg-config` knows how to compile with it. If it isn't in `/usr/local`, say where it is first:

```bash
export PKG_CONFIG_PATH=$HOME/.local/lib/pkgconfig
cc main.c $(pkg-config --cflags --libs tensor) -o main
```

With CMake, use `find_package(tensor REQUIRED)`, and link with `tensor::tensor`.

### WebAssembly

The library can run in a web browser, or in [Node](https://nodejs.org), on the CPU. This needs [Emscripten](https://emscripten.org), a C compiler for WebAssembly. On macOS:

```bash
brew install emscripten
```

On Linux, follow [its own instructions](https://emscripten.org/docs/getting_started/downloads.html). Then run the tests in Node, and install it:

```bash
make wasm_test
make PREFIX=$HOME/.local wasm_install
```

The headers are the same ones. The library goes in `lib/wasm32-emscripten`, so it can be next to the one for your computer. To compile a program with it, and run that in Node:

```bash
export PKG_CONFIG_PATH=$HOME/.local/lib/wasm32-emscripten/pkgconfig
emcc -O2 main.c $(pkg-config --cflags --libs tensor) -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -o main.js
node main.js
```

A program starts with 16 MB of memory, which is too little for most networks. The last two options let it have more, up to 4 GB.

### JavaScript

`make wasm_install` also installs `tensor.js`, next to the library. It's the whole library in one file, for JavaScript in a web page or in Node. It has the same functions as the headers, with the same names:

```html
<script src="tensor.js"></script>
<script>
tensor().then((t) => {
  const pool = t.tensor_pool_create(64 * 1024);
  const a = t.tensor_mat(pool, 2, 2, [1, 2, 3, 4]);
  console.log(t.tensor_data(t.tensor_matmul(pool, a, a))); // 7, 10, 15, 22
  t.tensor_pool_destroy(pool);
});
</script>
```

The few differences from C are at the top of [src/wasm/tensor.js](src/wasm/tensor.js). To see a network learn in a web page, run `make web`, then open `build/web/xor/index.html`. Its code is in [examples/xor](examples/xor/README.md).

## Testing and Running the Examples

```bash
make test   # build, and check the gradients and optimisers
make tensors # what a tensor is, and sums with them
make matmul # multiply matrices, which is most of the work in a network
make line   # learn the line that's closest to some points
make activations # make a line bend, with what goes between a network's layers
make norm   # keep the numbers in a network at a sensible size
make xor    # train a two-layer network to compute XOR
make xor_nn # the same, using the layer API
make softmax # turn scores into chances, and pick one of them
make iris   # classify real flowers by species, with cross-entropy
make mnist  # recognise handwritten digits (downloads 11 MB the first time)
make optimisers  # compare SGD, momentum and Adam
make overfitting # hold back overfitting with weight decay and dropout
make filters # find the edges in a picture with small filters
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
make CTENSOR_METAL=ON sampling # write with GPT-2 again, picking the next token in several ways
make CTENSOR_METAL=ON finetune # train GPT-2 some more on the books, then write with it (about half an hour the first time)
make CTENSOR_METAL=ON instruct # teach GPT-2 to answer questions, then ask it some (downloads another 13 MB the first time)
make CTENSOR_METAL=ON preference # show it which of two answers is better, so that it says when it doesn't know
make CTENSOR_METAL=ON search   # find the paragraph which answers a question, by its words and its meaning
make CTENSOR_METAL=ON grammar  # make it answer in a form which a program can read, such as JSON
make CTENSOR_METAL=ON tools    # teach it to ask for a sum or a fact, and answer with the result
make rotate # tell where each word is, by turning its numbers
make CTENSOR_METAL=ON evaluation   # ask a newer network of the same size the same questions (downloads another 270 MB the first time)
```

The [examples](examples/README.md) are meant to be read in order. The last of them, [reference](examples/reference/README.md), has no program: it lists every operation and layer, beside the same thing in PyTorch and Keras.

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
- `src/wasm/` — calls the library from JavaScript.
- `src/web/` — the buttons, charts and style which the demo pages share.
- `cmake/` — what `pkg-config` needs to find the library.
- `tests/` — the tests, including a comparison of backprop with finite differences.
- `examples/` — contains various example projects demonstrating the use of the library for different tasks.
