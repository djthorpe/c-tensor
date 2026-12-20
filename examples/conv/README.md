# Convolution

Recognises handwritten digits, as the [mnist](../mnist/README.md) example does, but with a **convolutional** network. Both kinds are trained side by side: the convolutional one is more accurate with 11 times fewer parameters, and copes much better when a digit moves.

```bash
make conv
```

It takes about a minute. Times are from an Apple M4 Max.

```
Dense network:
  linear   784 -> 128
  relu
  linear   128 -> 10
  101770 parameters

Convolutional network:
  image    28x28x1
  conv2d   1 -> 8, 3x3
  relu
  maxpool  2x2
  conv2d   8 -> 16, 3x3
  relu
  maxpool  2x2
  flatten
  linear   784 -> 10
  9098 parameters

Test accuracy       dense     conv
  epoch 1          96.53%   97.95%
  epoch 2          96.83%   98.23%
  epoch 3          97.44%   98.73%
  epoch 4          97.39%   98.76%
  training time      4.3s    32.6s

With the digits moved
  1 pixel          95.10%   97.99%
  2 pixels         81.45%   93.94%
  3 pixels         55.07%   81.50%
  4 pixels         31.61%   58.74%
  5 pixels         18.10%   38.24%
```

## The problem with a dense network

In the dense network every pixel has its own weight to every hidden unit. If it learns that a vertical stroke in the middle means a 1, it has learned nothing about the same stroke three pixels to the left. Each position has to be learned separately.

## Filters

A convolution uses one small set of weights, a **filter**, at every position. Here a filter is 3×3 pixels. Multiply it by the patch of image under it, add up the result, and that's one output value. Then slide along by one pixel and repeat. [filters](../filters/README.md) goes through it step by step.

A filter like this responds strongly wherever there's a vertical edge:

```
-1  0  1
-1  0  1
-1  0  1
```

Nobody writes the filters by hand. They start random, and training finds useful ones. The first layer has 8, so it turns one image into 8, each showing where its filter responded. These are called **channels**.

```mermaid
flowchart LR
    x["image<br/>[28,28,1]"] --> c1["conv2d<br/>8 filters, 3×3"] --> r1["relu"] --> p1["maxpool<br/>[14,14,8]"]
    p1 --> c2["conv2d<br/>16 filters, 3×3"] --> r2["relu"] --> p2["maxpool<br/>[7,7,16]"]
    p2 --> f["flatten<br/>[784]"] --> l["linear<br/>784→10"] --> z["10 logits"]
```

**Max pooling** keeps the largest value in each 2×2 block, which halves the width and height. It records that a filter responded, and roughly where. It also means the second layer's filters cover a larger part of the digit, so they can combine edges into corners and curves.

| | Parameters |
| --- | --- |
| First convolution | 3×3×1×8 + 8 biases = 80 |
| Second convolution | 3×3×8×16 + 16 biases = 1,168 |
| Linear | 784×10 + 10 biases = 7,850 |

Fewer parameters doesn't mean less work. Each filter is used at hundreds of positions, so training takes about 8 times longer.

## How it's built

`tensor_conv2d` is three operations you've already seen, plus one new one:

1. `tensor_unfold` copies the patch around every pixel into a row of a matrix: `[batch × rows × cols, 3 × 3 × channels]`. Beyond the edges of the image it uses zeros.
2. `tensor_reshape` views the filters as a matrix with one filter per column.
3. `tensor_matmul` multiplies the two: every patch by every filter.
4. `tensor_reshape` turns the result back into images.

So backpropagation only needed one new rule. A pixel is copied into up to nine patches, and its gradient is the sum of theirs. For max pooling, the largest value in each block gets all the gradient, as it's the only one which affected the result.

## Moving the digits

MNIST's digits are all centred. The second table moves every test digit left, right, up and down by a few pixels, and averages the four. Neither network was trained on moved digits.

At 2 pixels the dense network gets nearly one in five wrong, and the convolutional one about one in seventeen. But the convolutional network isn't immune. The filters work anywhere, but the last layer is still linear, and its weights do depend on position. Training on moved digits as well would help both.

The program exits with a failure if the convolutional network is below 98%, or below the dense one.

## What limits it

The trained network is gone as soon as the program ends, and using it again means another minute of training. For a larger network that could be days. [digits](../digits/README.md) saves it to a file instead.
