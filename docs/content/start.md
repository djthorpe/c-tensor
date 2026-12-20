---
title: Introduction
---

The purpose of this small tensor library is to demonstrate how to work with **tensors**
to create neural networks, for training and inference.
It's not intended to be a full-featured machine learning library, ready for production. The
[last example](/examples/reference) compares it with two which are: PyTorch and Keras.

You need git, make, CMake 3.20 or later, and a C compiler (clang or gcc). If you're
interested in using the library from JavaScript, you will also need Emscripten, and either
Node.js or a web browser. More information about installing these can be found in the
[GitHub repository](https://github.com/djthorpe/c-tensor#readme).

```bash
git clone https://github.com/djthorpe/c-tensor.git
cd c-tensor
make test
```

This [website](https://ctensor.mutablelogic.com/) lays out the examples as follows:

1. The examples are in order of increasing complexity, from [adding and multiplying tensors](/examples/tensors) to building and training neural networks.
2. Each example's use of tensors is explained, and additional notes may satisfy your curiosity or provide deeper insights.
3. Some of the examples have an interactive demonstration, in the "Demo" tab.
4. The source code in C is also shown, annotated with comments. The examples with a demo have it in JavaScript too.

The interactive demos run in your web browser with WebAssembly, using the same tensor library. As you'll discover, the examples require more memory
and computational resources as they get more complex, and a web browser would struggle to run the later ones. Those don't
have a demo, so I recommend running the C version on your own computer.

GPU support for Macs with Apple silicon is currently provided, and support for CUDA and Vulkan will come later.

## What's next

This set of examples is not yet complete. Examples of learning and inference with audio and images will follow (see the [issues on GitHub](https://github.com/djthorpe/c-tensor/issues) for other ideas). If you have specific requests or ideas for examples, feel free to contribute or open an issue. Similarly, if you find a mistake or something unclear in the examples, I'd appreciate a correction.

Thanks – David.
