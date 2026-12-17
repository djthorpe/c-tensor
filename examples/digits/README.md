# Digits

The other examples train a network, then throw it away. Here one program trains a network and saves it to a file, and another loads the file and uses it.

```bash
make digits        # load the saved network, training it first if there isn't one
make digits_train  # train it again
```

- [`train.c`](train.c) trains the convolutional network from the [conv](../conv/README.md) example for two epochs, then calls `nn_save`.
- [`main.c`](main.c) calls `nn_load`, then recognises digits. It has no training code, and nothing in it says which layers the network has. Those come from the file.

The first run takes about 20 seconds. After that it takes about a second, most of it spent testing 10,000 images.

```c
nn_save(net, "digits.gguf");

nn_t *net = nn_load(pool, NULL, "digits.gguf");
tensor_t *logits = nn_forward(pool, net, x);
```

## What's in the file

```
Contents of build/digits.gguf:
  general.architecture         "ctensor"
  ctensor.layer_count          9
  ctensor.layer.0.type         "image"
  ctensor.layer.0.rows         28
  ctensor.layer.0.cols         28
  ctensor.layer.0.channels     1
  ctensor.layer.1.type         "conv2d"
  ctensor.layer.2.type         "relu"
  ctensor.layer.3.type         "maxpool2d"
  ctensor.layer.3.size         2
  ctensor.layer.4.type         "conv2d"
  ctensor.layer.5.type         "relu"
  ctensor.layer.6.type         "maxpool2d"
  ctensor.layer.6.size         2
  ctensor.layer.7.type         "flatten"
  ctensor.layer.8.type         "linear"
  layer.1.weight               float32 [3,3,1,8]
  layer.1.bias                 float32 [8]
  layer.4.weight               float32 [3,3,8,16]
  layer.4.bias                 float32 [16]
  layer.8.weight               float32 [784,10]
  layer.8.bias                 float32 [10]
```

The file is 37 KB, nearly all of it the 9,098 weights and biases, at 4 bytes each. There are three parts:

1. **Metadata**: named values. These list the layers in order.
2. **A list of tensors**: the name, type and shape of each, and where its values are in the file.
3. **The values**, exactly as they are in memory.

Sizes which can be worked out aren't stored twice. `layer.8.weight` is [784,10], so layer 8 must have 784 inputs and 10 outputs.

A file may be damaged, or come from someone else, so the reader checks every length against the size of the file before using it.

## Why GGUF

[GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) is the format [llama.cpp](https://github.com/ggml-org/llama.cpp) uses for language models. It's simple enough to read and write in one C file, and there are tools which can open the result. For example, with Python's `gguf` package:

```bash
pip install gguf
gguf-dump build/digits.gguf
```

llama.cpp can open these files, but not run them. Running a network needs code for its layers, and llama.cpp has none for these.

One thing to know if you look inside: GGUF lists dimensions in the opposite order to this library. [784,10] here is stored as 10, 784. The values are in the same order.

These are the other common formats:

| Format | Used by | What's inside | Why not here |
| --- | --- | --- | --- |
| [safetensors](https://github.com/huggingface/safetensors) | Hugging Face | A JSON header, then the values | It needs a JSON parser, and metadata can only be text. Otherwise just as good. |
| [NPY and NPZ](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html) | NumPy | One array, or a zip file of several | There's no standard place to describe the network |
| [PyTorch `.pt`](https://pytorch.org/docs/stable/notes/serialization.html) | PyTorch | A zip file of Python objects, stored with pickle | It's hard to read without Python. Loading one can also run code hidden in it, unless the loader restricts that, as PyTorch now does by default. |
| [ONNX](https://onnx.ai) | Moving models between frameworks | The weights, and every operation as a graph | It describes far more than is needed here, and uses Protocol Buffers |

## What limits it

The network can only choose between ten answers. It can say that a picture is a 7, but it can't make anything new. With a small change in how it's used, a network which chooses can also write: [names](../names/README.md) chooses the next letter, again and again.
