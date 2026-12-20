# Filters

## What it does

Finds the edges in a picture, by sliding a small **filter** over it.

In [mnist](../mnist/README.md), every pixel has weights of its own. If that network learns what a stroke looks like in one place, it knows nothing about the same stroke somewhere else. A filter has only a few weights, here 3 × 3 of them, and uses the same ones at every pixel. So it finds the same thing wherever it is.

There are three operations for it:

| Operation | What it does |
| --- | --- |
| `tensor_conv2d` | Slides filters over a picture. This is called a **convolution** |
| `tensor_unfold` | Cuts out the patch around every pixel, which is the first half of a convolution |
| `tensor_maxpool2d` | Makes a picture smaller, by keeping the largest number in each block |

## How to make it

In C, for your computer:

```bash
make filters
```

In JavaScript, with [Node](https://nodejs.org). The library is compiled to WebAssembly for this, which needs [Emscripten](../../README.md#webassembly):

```bash
make filters_node
```

Both print the same numbers. The programs are [main.c](main.c) and [main.js](main.js).

There's also a page where you can draw a picture and change the filter, [index.html](index.html). To build it, run `make web`, then open `build/web/filters/index.html`.

## Finding edges

The picture is a 4, with 8 × 8 pixels. Each is 1 for ink (`#`), or 0 for paper:

```
 . . . . . . . .
 . # . . # . . .
 . # . . # . . .
 . # # # # . . .
 . . . . # . . .
 . . . . # . . .
 . . . . # . . .
 . . . . . . . .
```

There are two filters. One is for upright edges, and the other for flat ones:

```
-1  0  1     -1 -1 -1
-1  0  1      0  0  0
-1  0  1      1  1  1
```

To use one, put its middle over a pixel. Multiply each weight by the pixel under it, and add up the nine results. That's one number, which says how well the picture matches the filter there. Then move along by one pixel, and do it again.

The first filter gives a large number where there's ink on the right and paper on the left. Where it's the other way round, the number is below zero. Where both sides are the same, it's 0:

```
upright edges
  1  0 -1  1  0 -1  0  0
  2  0 -2  2  0 -2  0  0
  3  1 -2  2 -1 -3  0  0
  2  1 -1  2 -1 -3  0  0
  1  1  0  2 -1 -3  0  0
  0  0  0  3  0 -3  0  0
  0  0  0  2  0 -2  0  0
  0  0  0  1  0 -1  0  0
```

The right half of the 4 is one long stroke, and here it has 3 down its left side, and −3 down its right. The second filter does the same for the stroke across the middle:

```
flat edges
  1  1  1  1  1  1  0  0
  1  1  1  1  1  1  0  0
  0  1  2  2  1  0  0  0
 -1 -1 -1  0  0  0  0  0
 -1 -2 -3 -2 -1  0  0  0
  0  0  0  0  0  0  0  0
  0  0  0 -1 -1 -1  0  0
  0  0  0 -1 -1 -1  0  0
```

## Making it smaller

[relu](../activations/README.md) turns everything below zero into 0, and then **max pooling** keeps the largest number in each block of 2 × 2:

```
upright edges, smaller
  2  2  0  0
  3  2  0  0
  1  3  0  0
  0  2  0  0

flat edges, smaller
  1  1  1  0
  1  2  1  0
  0  0  0  0
  0  0  0  0
```

Each is a quarter of the size. They still say that an edge was found and roughly where, but not exactly which pixel it was at. That makes the next layer's work less, and it matters less if the picture moves a little.

## Learning a filter

Here the program starts with a filter of zeros. It's given the picture and the upright edges from above, and learns the weights which turn one into the other:

```
learning the first filter
step   0  loss 1.7500
step   1  loss 0.8725
step  10  loss 0.0028
step 100  loss 0.0000

the learned filter
 -1.00  0.00  1.00
 -1.00  0.00  1.00
 -1.00  0.00  1.00
```

It ends up with the filter that was written by hand. In a network, nobody writes the filters, and nobody says what each should find either. They learn whatever makes the loss at the end smaller, and edges are often among the first things they find.

<!-- notes -->

## One pixel, step by step

Here's the patch around row 2, column 3, counting from 0:

```
the patch around row 2, column 3
  0  0  1
  0  0  1
  1  1  1
times each filter: 2 and 2
```

For the upright edges, the column on the left is multiplied by −1, the one in the middle by 0, and the one on the right by 1:

```
left    0 + 0 + 1 = 1, times −1 = −1
middle                           0
right   1 + 1 + 1 = 3, times  1 =  3
                                 ---
                                  2
```

## How it's built

A convolution is a [matrix multiplication](../matmul/README.md), once the patches have been cut out:

1. `tensor_unfold` makes a matrix with a row for each pixel. Each row has the 9 pixels of the patch around it, so for this picture it's `[64, 9]`.
2. The filters are a matrix with a column for each, `[9, 2]`.
3. Multiplying them gives `[64, 2]`: every patch with every filter.
4. `tensor_reshape` turns that back into a picture.

A pixel at the edge has no neighbours on one side, so `tensor_unfold` puts zeros there. The result is the same size as the picture because of that.

## The shapes

A picture has four sizes, `[batch, rows, cols, channels]`:

- **batch** is how many pictures there are. Here it's 1.
- **channels** is how many numbers there are for each pixel. Here it's 1, and a colour picture has 3: red, green and blue.

The filters are `[size, size, in, out]`. `in` is the channels of the picture, and `out` is how many filters there are. Each filter makes a channel of its own, so the result here is `[1, 8, 8, 2]`.

The next layer's filters look at all of those channels together. One of them might want an upright edge and a flat edge next to each other, which is a corner. After max pooling, the same 3 × 3 filter also covers more of the picture.

## Why so few weights?

Going from 64 pixels to 64 numbers with a `[64, 64]` matrix would take 4,096 weights. A filter does it with 9, whatever the size of the picture. The cost is that it can only see what's near each pixel.

It isn't less work, though. The 9 weights are used 64 times each.

## The gradients

- **A filter:** each weight is used at every pixel, so its gradient is the sum from all of them. A whole picture's worth of examples goes into each weight, which is why one picture is enough to learn the filter here.
- **A pixel:** it's in up to nine patches, and its gradient is the sum from those.
- **Max pooling:** only the largest in each block affects the result, so it gets all of the gradient, and the others get 0.

## What limits it

Somebody had to know that edges matter here, and draw them, for the filter to learn. Finding edges also isn't an answer: a 1, a 4 and a 7 all have upright ones. It takes many filters, with more on top of them, to put the edges together, and a last layer to say which digit it is. [conv](../conv/README.md) trains all of that at once, from nothing but the pictures and their digits.
