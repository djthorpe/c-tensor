# Optimisers

Backpropagation gives a gradient for every weight. The **optimiser** decides how far to move each weight because of it. This example compares three, by training three copies of one network side by side. They start from the same weights and see the same batches of MNIST digits.

There's an operation for each of them, and one which they all need:

| Operation | What it does |
| --- | --- |
| `tensor_sgd` | Moves each weight against its gradient. Short for stochastic gradient descent |
| `tensor_momentum` | Moves it against the average of its last few gradients |
| `tensor_adam` | The same, with a step size of its own for each weight |
| `tensor_zero_grad` | Sets the gradients back to zero, as `tensor_backward` adds to them. The other three do this themselves, after each step |

The program has a network made of layers, so it calls `nn_sgd`, `nn_momentum` and `nn_adam`, which do the same for every weight in it.

```bash
make optimisers
```

Network:

```bash
  linear   784 -> 64
  sigmoid
  linear   64 -> 64
  sigmoid
  linear   64 -> 64
  sigmoid
  linear   64 -> 10
  59210 parameters
```

Training:

```bash
Loss                 SGD  momentum      Adam
learning rate          2         2     0.003
step 100          2.3451    2.3315    1.8452
step 200          1.9359    1.6735    0.7525
step 300          1.5630    0.7649    0.4110
step 400          1.0506    0.5196    0.3415
step 500          0.7148    0.3926    0.2826
step 600          0.5094    0.3587    0.2587
step 700          0.4017    0.2907    0.2473
step 800          0.3104    0.2506    0.2166
step 900          0.2774    0.2392    0.2031
epoch 1 loss      0.9825    0.7364    0.4939
epoch 1 test      92.76%    94.03%    94.80%
epoch 2 loss      0.1985    0.1656    0.1510
epoch 2 test      95.44%    95.04%    95.94%
epoch 3 loss      0.1363    0.1186    0.1087
epoch 3 test      95.37%    96.44%    96.21%
```

They all get there, but SGD and momentum barely learn at first, and Adam is well ahead by step 200.

## The three updates

| | Update | Extra memory |
| --- | --- | --- |
| **SGD** | `p -= lr × grad` | none |
| **Momentum** | `m = 0.9 m + 0.1 grad`<br/>`p -= lr × m` | one value per parameter |
| **Adam** | `m = 0.9 m + 0.1 grad`<br/>`v = 0.999 v + 0.001 grad²`<br/>`p -= lr × m / √v` | two values per parameter |

- **SGD** steps along the latest gradient only. It's an estimate from 64 images, so it's noisy.
- **Momentum** steps along a running average, `m`. Where gradients keep changing direction they cancel out. Where they agree, they add up.
- **Adam** adds a second average, `v`, of the gradient squared. `√v` is the typical size of that weight's gradient, so dividing by it makes every weight move by about `lr` per step, however small its gradient is.

`m` and `v` start at zero, so at first they're too small. Adam corrects for that: see `cpu_adam` in [`kernels.c`](../../src/kernel/cpu/kernels.c).

## Why this network is hard for SGD

A sigmoid's slope is never more than ¼, so each one a gradient passes back through shrinks it. These are the average sizes before any training:

| Layer | Average gradient |
| --- | --- |
| 4 (output) | 0.0167 |
| 3 | 0.0016 |
| 2 | 0.00037 |
| 1 (input) | 0.000038 |

The first layer's gradients are about 440 times smaller than the last's. This is called **vanishing gradients**. SGD uses one learning rate for them all, so the early layers hardly move. Adam evens the sizes out.

## Adam isn't always better

The learning rates here were the best of several tried for each optimiser. That matters: any optimiser looks bad with the wrong one. With the simpler network from the [mnist](../mnist/README.md) example (one hidden layer, relu), tuned the same way, all three come out about level after five epochs:

| | Learning rate | Test accuracy |
| --- | --- | --- |
| SGD | 0.01 | 91.98% |
| SGD | 0.1 (used in that example) | 97.07% |
| SGD | **0.5** | 97.81% |
| SGD | 2 | 23.62% (fails to learn) |
| Momentum | **0.5** | 97.52% |
| Adam | 0.001 | 97.54% |
| Adam | **0.003** | 97.62% |

A relu's slope is 1 for positive inputs, so it doesn't shrink gradients as a sigmoid does. Using relu fixes the cause. Adam copes with the effect.

What Adam does offer is a learning rate which rarely needs much tuning: 0.001 to 0.003 works well on both networks, where SGD's best went from 0.5 to 2.

The program exits with a failure if any of the three ends below 90%.

## What limits it

A better optimiser gets the loss down faster, but only on the images it's trained on. That's fine with 60,000 of them. With only a few, a network can learn them by heart, mistakes included, and then a lower loss is no help. [overfitting](../overfitting/README.md) shows this happening, and two ways to hold it back.
