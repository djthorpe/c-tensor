# Iris

Tells three species of iris apart from four measurements of the flower. This is classification: the answer is one of several categories, not a number.

The data is 150 real flowers, 50 of each species (setosa, versicolor, virginica). Each has its sepal length and width and petal length and width, in centimetres. Edgar Anderson measured them and R. A. Fisher published them in 1936. It's in [`iris.h`](iris.h).

```bash
make iris
```

## Training and test flowers

Every fifth flower is kept back: 30 for testing and 120 for training. The test flowers are never used to adjust the weights, so they show how the network does on flowers it hasn't seen.

The measurements are first standardised to mean 0 and standard deviation 1, using the training flowers' figures. Without that, measurements with bigger numbers (sepal length) would dominate ones with smaller numbers (petal width) at the start.

## The network

```mermaid
flowchart LR
    x["4 measurements"] --> l1["linear 4→8"] --> t["tanh"] --> l2["linear 8→3"] --> z["3 logits"]
    z --> ce["cross-entropy loss"]
    lab["species label (int32)"] --> ce
    z -.-> sm["softmax → probabilities"]
```

- The output is three **logits**, one score per species. They can be any size and either sign. The highest wins.
- **Cross-entropy** trains it. It applies softmax to the logits, takes the probability given to the right species, and the loss is `−log` of that. It's small when the network is confident and right, and large when it's confident and wrong.
- The gradient of cross-entropy with respect to the logits is `probabilities − onehot(species)`: raise the right species' score, and lower the others' by how much probability they wrongly took.
- **Softmax** (the dotted line) is used only for the printout, to show probabilities.
- The labels are int32 tensors: data that is used but never trained.

## What to expect

```
step    0  loss 1.1319  train  39.2%  test  66.7%
step  100  loss 0.0778  train  96.7%  test  93.3%
step  300  loss 0.0521  train  97.5%  test  96.7%
step 1000  loss 0.0391  train  98.3%  test  93.3%
```

- **Setosa** is always right: its petals are much smaller than the others'.
- **Versicolor and virginica overlap.** A few virginica flowers are the size of a typical versicolor, and no network can tell them apart from these four numbers. Those are the `<- wrong` rows.
- **Overfitting.** Test accuracy peaks around step 300 then drops a little, while training accuracy keeps rising. The network starts fitting quirks of its 120 training flowers that don't carry over to new ones. Stopping early, or a smaller network, avoids that.

The program exits with a failure if test accuracy is below 90%, so CI checks that training works.
