# Iris

Tells three species of iris apart from four measurements of the flower. This is classification: the answer is one of several categories, not a number.

The data is 150 real flowers, 50 of each species (setosa, versicolor, virginica). Each has its sepal length and width and petal length and width, in centimetres. Edgar Anderson measured them and R. A. Fisher published them in 1936. It's in [`iris.h`](iris.h).

```bash
make iris
```

Network:

```bash
  linear   4 -> 8
  tanh
  linear   8 -> 3
  67 parameters
```

## Training and test flowers

Every fifth flower is kept back: 30 for testing and 120 for training. The test flowers are never used to adjust the weights, so they show how the network does on flowers it hasn't seen.

The measurements are first standardised to mean 0 and standard deviation 1, using the training flowers' figures. Without that, measurements with bigger numbers (sepal length) would dominate ones with smaller numbers (petal width) at the start.

Training:

```bash
step    0  loss 1.1319  train  39.2%  test  66.7%
step  100  loss 0.0778  train  96.7%  test  93.3%
step  200  loss 0.0578  train  97.5%  test  93.3%
step  300  loss 0.0521  train  97.5%  test  96.7%
step  400  loss 0.0491  train  98.3%  test  96.7%
step  500  loss 0.0468  train  98.3%  test  96.7%
step  600  loss 0.0449  train  98.3%  test  93.3%
step  700  loss 0.0432  train  98.3%  test  93.3%
step  800  loss 0.0416  train  98.3%  test  93.3%
step  900  loss 0.0403  train  98.3%  test  93.3%
step 1000  loss 0.0391  train  98.3%  test  93.3%
```

## The network

```mermaid
flowchart LR
    x["4 measurements"] --> l1["linear 4→8"] --> t["tanh"] --> l2["linear 8→3"] --> z["3 logits"]
    z --> ce["cross-entropy loss"]
    lab["species label (int32)"] --> ce
    z -.-> sm["softmax → probabilities"]
```

- The output is three **logits**, one score per species. They can be any size and either sign. The highest wins. See [softmax](../softmax/README.md).
- **Cross-entropy** trains it. It applies softmax to the logits, takes the probability given to the right species, and the loss is `−log` of that. It's small when the network is confident and right, and large when it's confident and wrong.
- The gradient of cross-entropy with respect to the logits is `probabilities − onehot(species)`: raise the right species' score, and lower the others' by how much probability they wrongly took.
- **Softmax** (the dotted line) is used only for the printout, to show probabilities.
- The labels are int32 tensors: data that is used but never trained.

## What to expect

Inference with the test set:

```bash
Test flowers (cm):
sepal       petal                                         
  len   wid   len   wid  species         set   vers   virg
  5.0   3.6   1.4   0.2  setosa        99.9%   0.1%   0.0%
  4.9   3.1   1.5   0.1  setosa        99.9%   0.1%   0.0%
  5.8   4.0   1.2   0.2  setosa        99.9%   0.1%   0.0%
  5.1   3.8   1.5   0.3  setosa        99.9%   0.1%   0.0%
  4.8   3.4   1.9   0.2  setosa        99.9%   0.1%   0.0%
  4.7   3.2   1.6   0.2  setosa        99.9%   0.1%   0.0%
  4.9   3.1   1.5   0.2  setosa        99.9%   0.1%   0.0%
  5.1   3.4   1.5   0.2  setosa        99.9%   0.1%   0.0%
  5.1   3.8   1.9   0.4  setosa        99.9%   0.1%   0.0%
  5.0   3.3   1.4   0.2  setosa        99.9%   0.1%   0.0%
  6.5   2.8   4.6   1.5  versicolor     0.0%  96.6%   3.4%
  5.2   2.7   3.9   1.4  versicolor     0.0%  99.9%   0.1%
  5.6   2.9   3.6   1.3  versicolor     0.3%  99.7%   0.0%
  5.6   2.5   3.9   1.1  versicolor     0.0%  99.8%   0.2%
  6.4   2.9   4.3   1.3  versicolor     0.0%  99.9%   0.1%
  5.7   2.6   3.5   1.0  versicolor     0.1%  99.9%   0.0%
  5.4   3.0   4.5   1.5  versicolor     0.1%  99.8%   0.1%
  5.5   2.5   4.0   1.3  versicolor     0.0%  99.5%   0.5%
  5.6   2.7   4.2   1.3  versicolor     0.0%  99.8%   0.2%
  5.7   2.8   4.1   1.3  versicolor     0.0%  99.9%   0.0%
  6.5   3.0   5.8   2.2  virginica      0.0%   0.0% 100.0%
  7.2   3.6   6.1   2.5  virginica      0.0%   0.0% 100.0%
  5.8   2.8   5.1   2.4  virginica      0.0%   0.0% 100.0%
  6.0   2.2   5.0   1.5  virginica      0.0%  82.1%  17.9%  <- wrong
  6.7   3.3   5.7   2.1  virginica      0.0%   0.0% 100.0%
  7.2   3.0   5.8   1.6  virginica      0.0%  30.8%  69.2%
  6.1   2.6   5.6   1.4  virginica      0.0%  62.4%  37.6%  <- wrong
  6.9   3.1   5.4   2.1  virginica      0.0%   0.0% 100.0%
  6.7   3.3   5.7   2.5  virginica      0.0%   0.0% 100.0%
  5.9   3.0   5.1   1.8  virginica      0.0%   3.2%  96.8%

Test accuracy: 93.3%
```

- **Setosa** is always right: its petals are much smaller than the others'.
- **Versicolor and virginica overlap.** A few virginica flowers are the size of a typical versicolor, and no network can tell them apart from these four numbers. Those are the `<- wrong` rows.
- **Overfitting.** Test accuracy peaks around step 400 then drops a little, while training accuracy keeps rising. The network starts fitting quirks of its 120 training flowers that don't carry over to new ones. Stopping early, or a smaller network, avoids that.

The program exits with a failure if test accuracy is below 90%.

## What limits it

Somebody had to decide which four measurements matter, and then take them for every flower. For many things, such as a picture, nobody can say what to measure. In [mnist](../mnist/README.md), the network is given all the pixels, and works out for itself what to look for.
