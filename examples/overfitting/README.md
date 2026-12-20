# Overfitting

A network can score 100% on its training data by memorising it, and learn little that carries over to anything new. That's **overfitting**. This example makes it happen, then holds it back in two ways: **weight decay** and **dropout**.

There's an operation for each:

| Operation | What it does |
| --- | --- |
| `tensor_weight_decay` | Pulls every weight a little towards zero |
| `tensor_dropout` | Sets some of the numbers to zero, at random |

The program has a network made of layers, so it calls `nn_weight_decay` and `nn_dropout`, which use them.

```bash
make overfitting
```

The training set is only 1,000 MNIST digits, and 200 of them have been given the wrong label. Real datasets have mistakes too, though usually fewer. The four networks start from the same weights and see the same batches. Testing uses 10,000 digits they haven't seen, with the right labels.

```bash
  linear   784 -> 128
  relu
  dropout  0.5
  linear   128 -> 10
  101770 parameters
```

Training:

```
                        plain    decay  dropout     both
weight decay                0     0.03        0     0.03
dropout                     0        0      0.7      0.5

Test accuracy
  epoch 5               78.6%    78.0%    77.6%    78.0%
  epoch 10              79.7%    79.8%    81.5%    80.9%
  epoch 20              81.2%    83.3%    84.1%    83.2%
  epoch 30              77.9%    82.3%    84.3%    83.2%
  epoch 40              76.2%    81.7%    83.1%    82.7%
  epoch 50              76.1%    82.8%    83.9%    83.0%
  epoch 60              74.9%    81.9%    82.8%    83.7%
  epoch 70              73.3%    83.5%    81.9%    84.2%
  epoch 80              74.0%    83.4%    81.6%    83.8%
  epoch 90              73.6%    83.5%    81.8%    83.5%
  epoch 100             73.1%    82.3%    81.3%    82.9%

At the end
  training accuracy    100.0%    76.1%    94.9%    75.7%
  mistakes learned     100.0%     8.0%    74.5%     8.5%
  test accuracy         73.1%    82.3%    81.3%    82.9%
```

- **plain** learns the real patterns first, and is at its best around epoch 20. Then it starts memorising. By the end it has learned all 200 mistakes, and is worse on new digits than it was after 5 epochs.
- **decay** learns 8% of the mistakes. About 80% is the best training accuracy you'd want here, as the other 20% of the labels are wrong.
- **dropout** slows the memorising down, but doesn't stop it: three quarters of the mistakes get learned in the end.
- **both** does about as well as weight decay alone.

100% on the training set looks like the best result and is the worst one. Only data the network hasn't seen can tell you that.

## Weight decay

Every step, each weight is also pulled a little towards zero:

```
weight -= lr × decay × weight
```

A weight only stays large if the gradients keep pushing it back up. A pattern shared by many images does that. One mislabelled image doesn't push hard enough to keep the large weights needed to memorise it.

```c
nn_weight_decay(net, LEARNING_RATE, decay);
nn_sgd(net, LEARNING_RATE);
```

Too much stops the network learning the real patterns as well.

## Dropout

On every training step, each hidden unit is switched off with probability `p`, at random. The network can't rely on any one unit, or on a few units working together to recognise one image, so it has to spread what it learns.

```mermaid
flowchart LR
    x["784 pixels"] --> l1["linear 784→128"] --> r["relu"] --> d["dropout<br/>× random mask"] --> l2["linear 128→10"] --> z["10 logits"]
```

- It's a multiplication by a mask: 0 for units switched off, and `1 / (1 − p)` for the rest, so the total stays about the same.
- It's only for training. `nn_forward_train` switches it on. `nn_forward` leaves it off, so the finished network uses every unit.

## How much does it help without the mistakes?

Less. With 1,000 correctly labelled digits, the same network gives:

| | Test accuracy |
| --- | --- |
| Plain | 87.6% |
| Weight decay 0.01 | 88.0% |
| Dropout 0.5 | 88.6% |
| Plain, with 4,000 digits | 92.9% |

(The first three are averages of three runs, and the last is a single run.) More data helps far more than either method, when you can get it.

## Choosing the strengths

The decay and dropout values were chosen by trying several and testing on 10,000 *training* images which this example doesn't use. Choosing them with the test set would be a quiet way of overfitting to it, and the test accuracy would look better than it should. Data set aside for making choices is called a **validation set**.

The program exits with a failure unless all three beat the plain network by at least 3 points.

## What limits it

Both methods hold back a network which isn't well suited to pictures. Each pixel has weights of its own, so what it learns about a shape in one place is no use anywhere else. A network which looks for the same shapes everywhere needs far fewer weights, and does better: see [conv](../conv/README.md).
