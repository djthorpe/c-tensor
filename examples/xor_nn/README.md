# XOR with layers

The same network as [`xor`](../xor/README.md), built with the layer API in `tensor/nn.h`:

```c
nn_t *net = nn_create(params, rng);
nn_linear(net, 2, 4);   // W [2,4], b [4]
nn_tanh(net);
nn_linear(net, 4, 1);   // W [4,1], b [1]
nn_sigmoid(net);
```

Each training step is then:

```c
tensor_pool_zero(step);
tensor_t *y = nn_forward_train(step, net, x);
tensor_t *loss = tensor_mse(step, y, target);
tensor_backward(loss);
nn_sgd(net, LEARNING_RATE);
```

The training and inference process is the same as in `xor`, but the network is now built using the layer API, which manages the weights, biases, and forward/backward passes automatically.

```bash
make xor_nn
```

## What's different from `xor`

- The network owns its weights and biases, and `nn_sgd` updates them all.
- `nn_forward_train` builds the same graph as `xor` does by hand: a linear layer is `matmul` then `add`.
- `tensor_mse` is one op, with one backward step, `2(y − target)/N`, rather than `sub`, `mul` and `mean`.
- Weights start with standard deviation `1/√in` rather than 1, so the network's starting loss differs slightly. [optimisers](../optimisers/README.md#how-large-should-the-weights-be-at-the-start) says why.
- The program exits with a failure if any answer is wrong.

## What limits it

XOR only has four possible inputs, and the network is trained on all of them. So this says nothing about how well it copes with something it hasn't seen, which is the reason for training most networks. [iris](../iris/README.md) keeps some real flowers apart to find out.
