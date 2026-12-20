# Every operation, beside PyTorch and Keras

There's no program here. It's a list to look things up in: every operation in the library, then every layer, with what to write for the same thing in two well-known libraries for Python.

- **PyTorch** runs each operation straight away, as this library does. A lot of research is published as PyTorch code.
- **Keras** is mostly used by its layers. It runs on top of another library, which is often **TensorFlow**.

The operations from the first five examples are here, with many which come later. There's no need to read it all: look for the names you know, and come back when there's a new one. Each name links to the example which explains it. The last part is about [what's different](#whats-different), as two functions with the same name don't always give the same numbers.

In the tables, the names of the arguments are those in `tensor.h` and `nn.h`. The pool, which is always the first one, is left out. `in` means something else in Python, so there it's `in_`. The Python code needs these lines first:

```python
import torch
from torch import nn
import torch.nn.functional as F

import keras
from keras import ops, layers
import keras_hub  # a separate package, only for the rows which name it
```

TensorFlow has most of the operations too, under names such as `tf.matmul`, `tf.nn.softmax` and `tf.nn.conv2d`.

## Making tensors

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| `tensor_create` | Makes a tensor from a list of numbers and a shape | `torch.tensor(data).reshape(dims)` | `ops.reshape(data, dims)` |
| `tensor_create_int32` | The same, for whole numbers | `torch.tensor(data, dtype=torch.int32).reshape(dims)` | `ops.reshape(ops.convert_to_tensor(data, dtype="int32"), dims)` |
| `tensor_scalar` | Makes a tensor of one number | `torch.tensor(value)` | `ops.convert_to_tensor(value)` |
| `tensor_vec` | Makes a row of `n` numbers | `torch.tensor(data)` | `ops.convert_to_tensor(data)` |
| `tensor_mat` | Makes a matrix | `torch.tensor(data).reshape(rows, cols)` | `ops.reshape(data, (rows, cols))` |
| `tensor_randn` | Makes a tensor of random numbers around zero | `torch.randn(dims) * stddev` | `keras.random.normal(dims, stddev=stddev)` |
| [`tensor_slice`](../tensors/README.md) | Takes `n` of the rows | `t[start:start + n]` | `t[start:start + n]` |
| [`tensor_reshape`](../tensors/README.md) | Gives the same numbers another shape | `t.reshape(dims)` | `ops.reshape(t, dims)` |
| [`tensor_pack`](../quantisation/README.md) | Stores the numbers in 16, 8 or 4 bits each | `t.half()`, for 16 bits | `ops.cast(t, "float16")`, for 16 bits |
| [`tensor_unpack`](../quantisation/README.md) | Turns them back into 32 bits | `t.float()` | `ops.cast(t, "float32")` |

## Arithmetic

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`tensor_add`](../tensors/README.md) | Adds each number to the one in the same place | `a + b` | `a + b` |
| [`tensor_sub`](../tensors/README.md) | Subtracts, in the same way | `a - b` | `a - b` |
| [`tensor_mul`](../tensors/README.md) | Multiplies, in the same way | `a * b` | `a * b` |
| [`tensor_sum`](../tensors/README.md) | Adds up all of the numbers | `a.sum()` | `ops.sum(a)` |
| [`tensor_mean`](../tensors/README.md) | Works out their average | `a.mean()` | `ops.mean(a)` |

## Matrices and tables

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`tensor_matmul`](../matmul/README.md) | Multiplies each row of `a` by each column of `b` | `a @ b` | `a @ b` |
| [`tensor_matmul_t`](../matmul/README.md) | Multiplies each row of `a` by each row of `b` | `a @ b.T` | `a @ ops.transpose(b)` |
| [`tensor_transpose`](../matmul/README.md) | Swaps two dimensions, `i` and `j` | `t.transpose(i, j)` | `ops.swapaxes(t, i, j)` |
| [`tensor_gather`](../names/README.md) | Looks up rows of `a` by their numbers, `b` | `a[b]` | `ops.take(a, b, axis=0)` |

PyTorch has a `gather` as well, but it does something else: it picks single numbers, not rows.

## Pictures

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`tensor_conv2d`](../filters/README.md) | Slides filters over a picture | `F.conv2d(x, w, padding="same")` | `ops.conv(x, w, padding="same")` |
| [`tensor_unfold`](../filters/README.md) | Cuts out the patch around every pixel | `F.unfold(x, size, padding=size // 2)` | `ops.image.extract_patches(x, size, strides=1, padding="same")` |
| [`tensor_maxpool2d`](../filters/README.md) | Keeps the largest number in each block | `F.max_pool2d(x, size)` | `ops.max_pool(x, size)` |

Keras keeps its pictures and filters in the same order as this library. PyTorch [doesn't](#pictures-and-weights-are-the-other-way-round-in-pytorch).

## Activations

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`tensor_sigmoid`](../activations/README.md) | Squeezes each number to between 0 and 1 | `torch.sigmoid(a)` | `ops.sigmoid(a)` |
| [`tensor_tanh`](../activations/README.md) | Squeezes it to between −1 and 1 | `torch.tanh(a)` | `ops.tanh(a)` |
| [`tensor_relu`](../activations/README.md) | Turns anything below 0 into 0 | `F.relu(a)` | `ops.relu(a)` |
| [`tensor_gelu`](../activations/README.md) | The same, with a smooth curve | `F.gelu(a, approximate="tanh")` | `ops.gelu(a)` |
| [`tensor_silu`](../activations/README.md) | A smooth curve which is simpler to work out | `F.silu(a)` | `ops.silu(a)` |

## Keeping numbers a sensible size

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`tensor_layernorm`](../norm/README.md) | Shifts and scales each row, to a mean of 0 and a variance of 1 | `F.layer_norm(a, a.shape[-1:])` | `layers.LayerNormalization(epsilon=1e-5, center=False, scale=False)(a)` |
| [`tensor_rmsnorm`](../norm/README.md) | Only scales each row | `F.rms_norm(a, a.shape[-1:], eps=epsilon)` | `ops.rms_normalization(a, epsilon=epsilon)` |
| [`tensor_dropout`](../overfitting/README.md) | Sets some of the numbers to zero, at random | `F.dropout(a, p)` | `keras.random.dropout(a, p)` |

## Positions

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`tensor_turns`](../rotate/README.md) | Works out the angles for a number of positions | `torch.polar(torch.ones_like(angles), angles)` | Part of the one below |
| [`tensor_rotate`](../rotate/README.md) | Turns each row by the angles for its position | `torch.view_as_complex(pairs) * turns` | `keras_hub.layers.RotaryEmbedding(max_wavelength=base)(a)` |

PyTorch has no single function for either of these, so networks written with it bring their own. The code above is one way to do it, with each pair of numbers as a complex number. **KerasHub** is a separate package, with the parts of language networks. It pairs the first half of each row with the second half, and not each number with the one next to it. So weights trained with one need putting in another order for the other.

## Scores and losses

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`tensor_softmax`](../softmax/README.md) | Turns each row of scores into chances | `F.softmax(logits, dim=-1)` | `ops.softmax(logits)` |
| [`tensor_argmax`](../softmax/README.md) | Says which score in each row is the highest | `a.argmax(dim=-1)` | `ops.argmax(a, axis=-1)` |
| [`tensor_mse`](../line/README.md) | The loss for numbers: the mean of the squares of the errors | `F.mse_loss(y, target)` | `keras.losses.MeanSquaredError()(target, y)` |
| [`tensor_cross_entropy`](../softmax/README.md) | The loss for choosing one of several classes | `F.cross_entropy(logits, labels.long(), ignore_index=-1)` | `keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=-1)(labels, logits)` |
| [`tensor_log_chance`](../preference/README.md) | Says how likely a whole answer is | `-F.cross_entropy(logits, labels.long(), ignore_index=-1, reduction="sum")` | `-keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=-1, reduction="sum")(labels, logits)` |
| [`tensor_prefer`](../preference/README.md) | The loss for the better of two answers | `-F.logsigmoid(beta * (better - worse - before))` | `-ops.log_sigmoid(beta * (better - worse - before))` |

The losses in Keras take the right answer first, and the network's answer second.

## Picking at random

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`tensor_sample`](../softmax/README.md) | Picks one from each row, by its chance | `torch.multinomial(F.softmax(logits / temperature, dim=-1), 1).squeeze(-1)` | `ops.squeeze(keras.random.categorical(logits / temperature, 1), -1)` |
| [`tensor_pick`](../sampling/README.md) | The same, after leaving some out or making them less likely | In another package, Transformers: the `top_k`, `top_p` and `repetition_penalty` of `generate` | In KerasHub: `keras_hub.samplers.TopKSampler` and `TopPSampler` |

## Training

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`tensor_param`](../line/README.md) | Marks a tensor as numbers to be learned | `nn.Parameter(t)` | `keras.Variable(t)` |
| [`tensor_backward`](../line/README.md) | Works out the gradients | `loss.backward()` | `tape.gradient(loss, params)`, from TensorFlow |
| [`tensor_zero_grad`](../optimisers/README.md) | Sets the gradients back to zero | `optimizer.zero_grad()` | Not needed, as each `tape` starts again |
| [`tensor_sgd`](../optimisers/README.md) | Moves each weight against its gradient | `torch.optim.SGD(params, lr)` | `keras.optimizers.SGD(lr)` |
| [`tensor_momentum`](../optimisers/README.md) | Moves it against the average of its last few gradients | `torch.optim.SGD(params, lr * (1 - beta), momentum=beta)` | `keras.optimizers.SGD(lr * (1 - beta), momentum=beta)` |
| [`tensor_adam`](../optimisers/README.md) | The same, with a step size of its own for each weight | `torch.optim.Adam(params, lr)` | `keras.optimizers.Adam(lr)` |
| [`tensor_weight_decay`](../overfitting/README.md) | Pulls every weight a little towards zero | `torch.optim.AdamW(params, lr, weight_decay=decay)` | `keras.optimizers.AdamW(lr, weight_decay=decay)` |
| [`tensor_clip_grad`](../books_gpt/README.md) | Makes the gradients smaller, if they're too large together | `nn.utils.clip_grad_norm_(params, max)` | `keras.optimizers.SGD(lr, global_clipnorm=max)` |
| [`tensor_run`](../lazy/README.md) | Runs a list of operations, after planning the memory for them | `torch.compile` also plans ahead, for a function | `tf.function` does, in TensorFlow |
| [`tensor_keep`](../lazy/README.md) | Keeps a result, and its gradients, after the list has run | `t.retain_grad()`, for the gradients | Return it from the function |

Here an optimiser is one function, which is called at every step. In PyTorch and Keras it's an object, made once, which remembers its averages. Its `step()` in PyTorch, or `apply_gradients()` in Keras, then changes the weights.

Weight decay is an option of the optimiser in both. Here it's a function of its own, which works with any of the three.

## Looking inside

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| `tensor_print` | Prints the shape and the numbers | `print(t)` | `print(t)` |
| `tensor_ndims` | Says how many dimensions there are | `t.ndim` | `ops.ndim(t)` |
| `tensor_dim` | Says how large one of them is | `t.shape[i]` | `t.shape[i]` |
| `tensor_nelems` | Says how many numbers there are | `t.numel()` | `ops.size(t)` |
| `tensor_dtype` | Says how they're stored, such as float32 | `t.dtype` | `t.dtype` |
| `tensor_bytes` | Says how much memory they take | `t.nbytes` | `ops.convert_to_numpy(t).nbytes` |
| `tensor_dtype_bytes` | Says how much `n` numbers would take | `n * dtype.itemsize` | `n * dtype.size` |
| `tensor_item` | Returns the number in a tensor of one | `t.item()` | `float(t)` |
| `tensor_data` | Returns the numbers themselves | `t.numpy()` | `ops.convert_to_numpy(t)` |
| `tensor_data_int32` | The same, for whole numbers | `t.numpy()` | `ops.convert_to_numpy(t)` |
| `tensor_grad` | Returns the gradients | `t.grad` | What `tape.gradient` returned |
| `tensor_id` | Returns a number which only this tensor has | `id(t)` | `id(t)` |

## Layers

A layer keeps its own weights, so that a network can be written as a list of them. `nn.h` has the functions which add one. [xor_nn](../xor_nn/README.md) is the first example which uses them.

A layer in PyTorch is told the size of its input and its output, as here. In Keras it's only told the size of its output, and finds out the rest when it's first used.

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`nn_create`](../xor_nn/README.md) | Starts a network | `nn.Sequential()` | `keras.Sequential()` |
| [`nn_linear`](../xor_nn/README.md) | Multiplies by weights, and adds a bias | `nn.Linear(in_, out)` | `layers.Dense(out)` |
| [`nn_tanh`](../xor_nn/README.md) | An activation | `nn.Tanh()` | `layers.Activation("tanh")` |
| [`nn_sigmoid`](../xor_nn/README.md) | An activation | `nn.Sigmoid()` | `layers.Activation("sigmoid")` |
| [`nn_relu`](../mnist/README.md) | An activation | `nn.ReLU()` | `layers.Activation("relu")` |
| [`nn_gelu`](../activations/README.md) | An activation | `nn.GELU(approximate="tanh")` | `layers.Activation(ops.gelu)` |
| [`nn_dropout`](../overfitting/README.md) | Sets some of the numbers to zero, while training | `nn.Dropout(p)` | `layers.Dropout(p)` |
| [`nn_image`](../conv/README.md) | Treats each row as a picture | `nn.Unflatten(1, (channels, rows, cols))` | `layers.Reshape((rows, cols, channels))` |
| [`nn_conv2d`](../conv/README.md) | Slides filters over it, and adds a bias | `nn.Conv2d(in_, out, size, padding="same")` | `layers.Conv2D(out, size, padding="same")` |
| [`nn_maxpool2d`](../conv/README.md) | Keeps the largest number in each block | `nn.MaxPool2d(size)` | `layers.MaxPooling2D(size)` |
| [`nn_flatten`](../conv/README.md) | Turns each picture back into a row | `nn.Flatten()` | `layers.Flatten()` |
| [`nn_layernorm`](../names_gpt/README.md) | Brings each row back to a sensible size, with a scale and a shift which are learned | `nn.LayerNorm(width)` | `layers.LayerNormalization(epsilon=1e-5)` |
| [`nn_rmsnorm`](../evaluation/README.md) | The same, with only a scale | `nn.RMSNorm(width, eps=epsilon)` | `layers.RMSNormalization(epsilon=epsilon)` |

### Layers for text

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`nn_embedding`](../names/README.md) | Looks up a row for each character, and joins them | `nn.Embedding(count, size)`, then `nn.Flatten()` | `layers.Embedding(count, size)`, then `layers.Flatten()` |
| [`nn_rnn`](../names_gru/README.md) | Remembers what came before | `nn.RNN(in_, hidden)` | `layers.SimpleRNN(hidden)` |
| [`nn_gru`](../names_gru/README.md) | The same, with gates which keep or forget | `nn.GRU(in_, hidden)`, which is a little different | `layers.GRU(hidden, reset_after=False)` |
| [`nn_tokens`](../names_gpt/README.md) | Looks up a row for each token, and adds one for its position | Two of `nn.Embedding`, added together | `keras_hub.layers.TokenAndPositionEmbedding(count, length, width)` |
| [`nn_tokens_only`](../evaluation/README.md) | The same, without the positions | `nn.Embedding(count, width)` | `layers.Embedding(count, width)` |
| [`nn_transformer`](../names_gpt/README.md) | Looks back at the earlier tokens, then thinks | `nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0, batch_first=True, norm_first=True)` | `keras_hub.layers.TransformerDecoder(4 * width, heads, normalize_first=True)` |
| [`nn_transformer_with`](../gpt2/README.md) | The same, as GPT-2 has it | Add `activation=nn.GELU(approximate="tanh")` | Add `activation=ops.gelu` |
| [`nn_transformer_as`](../evaluation/README.md) | The same, as newer networks have it | Written by hand, around `F.scaled_dot_product_attention` | Written by hand, around `ops.dot_product_attention` |
| [`nn_scores`](../gpt2/README.md) | Scores every token, using the table from the first layer | `x @ tokens.weight.T` | `layers.ReversibleEmbedding(count, width)`, called with `reverse=True` |

Both of the ready-made transformers have a bias after each matrix in the attention. `nn_transformer` leaves those out, so the closest match is `nn_transformer_with` and `NN_ATTENTION_BIAS`. PyTorch's also looks ahead unless it's told not to, with `src_mask`.

### Running and training

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| [`nn_forward`](../iris/README.md) | Runs the network, to use it | `net(x)`, after `net.eval()` and inside `torch.no_grad()` | `net(x, training=False)` |
| [`nn_forward_train`](../xor_nn/README.md) | Runs it for a training step | `net(x)`, after `net.train()` | `net(x, training=True)` |
| [`nn_forward_step`](../names_gru/README.md) | Runs one step of a network which remembers | `nn.RNNCell(in_, hidden)(x, h)` | `layers.SimpleRNNCell(hidden)(x, [h])` |
| [`nn_forward_step_train`](../names_gru/README.md) | The same, for a training step | The same | The same |
| [`nn_memory_create`](../faster_writing/README.md) | Makes room to remember the tokens it has read | In Transformers: `use_cache` | Part of the one below |
| [`nn_generate`](../names_gpt/README.md) | Writes text, one token at a time | In Transformers: `generate` | In KerasHub: `generate` |
| [`nn_sgd`](../xor_nn/README.md) | Changes every weight, as `tensor_sgd` does | `torch.optim.SGD(net.parameters(), lr)` | `keras.optimizers.SGD(lr)` |
| [`nn_momentum`](../optimisers/README.md) | As `tensor_momentum` | As in [training](#training) | As in [training](#training) |
| [`nn_adam`](../optimisers/README.md) | As `tensor_adam` | `torch.optim.Adam(net.parameters(), lr)` | `keras.optimizers.Adam(lr)` |
| [`nn_weight_decay`](../overfitting/README.md) | As `tensor_weight_decay`, leaving out the biases | `AdamW`, with two groups of weights | `AdamW`, and its `exclude_from_weight_decay` |
| [`nn_clip_grad`](../books_gpt/README.md) | As `tensor_clip_grad` | `nn.utils.clip_grad_norm_(net.parameters(), max)` | `global_clipnorm=max`, for the optimiser |
| [`nn_zero_grad`](../names_gru/README.md) | Sets every gradient back to zero | `net.zero_grad()` | Not needed |

### Looking inside, and saving

| c-tensor | What it does | PyTorch | Keras |
| --- | --- | --- | --- |
| `nn_print` | Prints the layers | `print(net)` | `net.summary()` |
| `nn_weight` | Returns the weights of a layer | `net[0].weight` | `net.layers[0].kernel` |
| `nn_find` | Returns anything a layer learns, by its name | `net.get_parameter("0.bias")` | `net.layers[0].bias` |
| [`nn_save`](../digits/README.md) | Saves the layers and the weights | `torch.save(net.state_dict(), path)`, which is only the weights | `net.save(path)` |
| [`nn_load`](../digits/README.md) | Loads them | `net.load_state_dict(torch.load(path))`, after making the same layers | `keras.models.load_model(path)` |
| [`nn_save_as`](../quantisation/README.md) | Saves the weights in fewer bits | In another package, torchao | `net.quantize("int8")`, then `net.save(path)` |
| `nn_load_unpacked` | Loads them back into 32 bits, to train some more | – | – |
| [`nn_lora`](../finetune/README.md) | Adds thin matrices to train, in place of the weights | In another package, PEFT: `LoraConfig(r=rank)` | `layer.enable_lora(rank)` |
| [`nn_lora_merge`](../finetune/README.md) | Adds what they learned to the weights | In PEFT: `merge_and_unload()` | Done by `net.save(path)` |
| [`nn_lora_save`](../finetune/README.md) | Saves only the thin matrices | In PEFT: `save_pretrained(path)` | In KerasHub: `save_lora_weights(path)` |
| [`nn_lora_load`](../finetune/README.md) | Loads them | In PEFT: `PeftModel.from_pretrained(net, path)` | In KerasHub: `load_lora_weights(path)` |

## The same network, three times

This is the network from [xor_nn](../xor_nn/README.md), which learns that two inputs which differ give 1, and two which are the same give 0. `x` has the four pairs of inputs, and `target` the four answers.

In C, with this library:

```c
nn_t *net = nn_create(params, rng);
nn_linear(net, 2, 4);
nn_tanh(net);
nn_linear(net, 4, 1);
nn_sigmoid(net);

for (int i = 0; i < 5000; i++)
{
    tensor_pool_zero(step);
    tensor_t *y = nn_forward_train(step, net, x);
    tensor_t *loss = tensor_mse(step, y, target);
    tensor_backward(loss);
    nn_sgd(net, 1.0f);
}
```

PyTorch is nearly the same, line by line:

```python
net = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1), nn.Sigmoid())
optimizer = torch.optim.SGD(net.parameters(), lr=1.0)

for i in range(5000):
    optimizer.zero_grad()
    y = net(x)
    loss = F.mse_loss(y, target)
    loss.backward()
    optimizer.step()
```

Keras hides the loop. The loss and the optimiser are given to `compile`, and `fit` does the rest:

```python
net = keras.Sequential([
    layers.Dense(4, activation="tanh"),
    layers.Dense(1, activation="sigmoid"),
])
net.compile(optimizer=keras.optimizers.SGD(1.0), loss="mse")
net.fit(x, target, batch_size=4, epochs=5000, verbose=0)
```

To see each step, the loop can be written out with TensorFlow. What happens inside the `with` is recorded on a **tape**, which is then played backwards to find the gradients. It's the same idea as the graph here, which every operation adds itself to:

```python
import tensorflow as tf

optimizer = keras.optimizers.SGD(1.0)
for i in range(5000):
    with tf.GradientTape() as tape:
        y = net(x, training=True)
        loss = ops.mean((y - target) ** 2)
    gradients = tape.gradient(loss, net.trainable_weights)
    optimizer.apply_gradients(zip(gradients, net.trainable_weights))
```

## What's different

Most of the rows were checked by giving the same numbers to all three libraries: PyTorch 2.16, and Keras 3.16 with TensorFlow 2.22. The results only match because of these details.

### Memory comes from a pool

Python frees a tensor when nothing uses it. C doesn't, so every function here is told which **pool** to take its memory from, and `tensor_pool_zero` frees everything in the pool at once. There's one pool for the weights, which last, and one for each step.

Errors are different too. Python stops at the line which went wrong. Here a function returns `NULL`, and so does everything which is given that `NULL`. It only has to be checked once, at the end.

### A smaller tensor repeats in fewer ways

In `tensor_add`, `tensor_sub` and `tensor_mul`, `b` can be smaller than `a`, if its shape is the end of `a`'s. Adding `[3]` to `[4, 3]` adds it to each of the 4 rows. The other two do this as well, and more: either side can be the smaller one, and a dimension of 1 stretches to any size. So `[4, 1]` and `[4, 3]` can be added there, and not here.

### Pictures and weights are the other way round in PyTorch

| | c-tensor and Keras | PyTorch |
| --- | --- | --- |
| Pictures | `[batch, rows, cols, channels]` | `[batch, channels, rows, cols]` |
| Filters | `[size, size, in, out]` | `[out, in, size, size]` |
| Weights of a linear layer | `[in, out]` | `[out, in]` |

`x.permute(0, 3, 1, 2)` turns the pictures into PyTorch's order. `F.unfold` returns its patches in another order as well: `[batch, channels * size * size, pixels]`.

### Networks start with different weights

A linear layer here starts with random weights which are usually within 1/√in of zero, with a bias of zero. In PyTorch they're between −1/√in and 1/√in, all equally likely, and so is the bias. Keras looks at both sizes, and picks from −√(6 / (in + out)) to √(6 / (in + out)), with a bias of zero.

For 256 inputs and 512 outputs, the standard deviation is 0.062 here, 0.036 in PyTorch and 0.051 in Keras. So the same network with the same learning rate doesn't learn in quite the same way.

### Momentum is counted differently

Here it's an average: 0.9 of the old one, and 0.1 of the latest gradient. The other two leave out the 0.1, and add up the gradients. The steps are then 10 times as large, so a learning rate for one is wrong for the other. That's the `lr * (1 - beta)` in the table.

### There are two versions of gelu

One is exact, and the other is a close approximation which is quicker to work out. GPT-2 was trained with the approximation, so it's the one here. `F.gelu` and Keras's `"gelu"` are the exact one, unless they're asked for the other. Keras's `ops.gelu` is the approximation.

### There are two versions of the GRU

Its reset gate can forget some of the memory before it's multiplied by the weights, or afterwards. Here it's before. In PyTorch it's after, with no way to change it. Keras has both, and uses the second unless it's given `reset_after=False`.

### Small numbers which prevent a division by zero

`tensor_layernorm` adds 0.00001 to the variance, as PyTorch does. Keras adds 0.001 unless it's told otherwise, which is enough to change the answers of a network trained elsewhere.

### Labels are int32

The right answers for `tensor_cross_entropy` are int32 here. PyTorch wants them as int64, which is what `labels.long()` is for. A label of −1 is ignored here. In PyTorch it's −100, and in Keras there isn't one, unless it's given.

## What limits it

This library is for learning from, and the other two are for getting work done. These are some of the things they have, which aren't here:

- **More kinds of hardware.** They run on NVIDIA's GPUs, and can share the work between many computers. Here it's the processor, or the GPU of a Mac.
- **More kinds of numbers.** They can train with 16 bits for each number, which takes half of the memory. Here training always uses 32.
- **More operations and layers.** There are hundreds of them, for sound, video and much else. Here a tensor has up to 4 dimensions, and there's only what the examples need.
- **Networks which are ready to use.** Thousands have been published for PyTorch, with their weights.

In exchange, all of this library can be read. To see what any of the operations does, with its gradients, look for its name in `src/tensor/ops.c`.

A list of operations doesn't say how to put them together. [xor](../xor/README.md) does that by hand, with a few of them, and makes a network which learns.
