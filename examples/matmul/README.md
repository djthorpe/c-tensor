# Multiplying matrices

## What it does

Works out what a fruit stall earns each day, with its own prices and with those of the stall next door. Multiplying two matrices does all of it at once, and it's most of the work in every network.

A **matrix** is a tensor with rows and columns. There are two here. One is what was sold, with a row for each day:

| Sold | Apples | Pears | Plums |
| --- | ---: | ---: | ---: |
| Saturday | 6 | 1 | 10 |
| Sunday | 5 | 5 | 3 |

The other is the prices, with a column for each stall:

| Prices | This stall | Next door |
| --- | ---: | ---: |
| Apples | 3 | 2 |
| Pears | 4 | 5 |
| Plums | 1 | 2 |

There are three operations here:

| Operation | What it does |
| --- | --- |
| `tensor_matmul` | Multiplies each row of one matrix by each column of another, and adds up the results |
| `tensor_transpose` | Turns a matrix on its side, so that rows become columns |
| `tensor_matmul_t` | The same as `tensor_matmul`, for when the second matrix is on its side |

## How to make it

In C, for your computer:

```bash
make matmul
```

In JavaScript, with [Node](https://nodejs.org). The library is compiled to WebAssembly for this, which needs [Emscripten](../../README.md#webassembly):

```bash
make matmul_node
```

Both print the same numbers. The programs are [main.c](main.c) and [main.js](main.js).

There's also a page where you can change the numbers, [index.html](index.html). To build it, run `make web`, then open `build/web/matmul/index.html`.

## A row and a column

On Saturday, this stall earned 6 × 3 for its apples, 1 × 4 for its pears and 10 × 1 for its plums. Together that's 32.

So it takes a row of the first matrix and a column of the second, multiplies them one by one, and adds up the results. `tensor_matmul` does this for every row with every column:

```
sold x prices [2,2]
    32.0000   37.0000
    38.0000   41.0000
```

There's a row for each day, and a column for each stall. With the prices next door, Saturday would have been worth 37.

## Adding a bias

Each stall also pays rent, which is the same every day: 5 for this one, and 8 next door. Adding −5 and −8 to each row takes it off:

```
after the rent [2,2]
    27.0000   29.0000
    33.0000   33.0000
```

This is what a **layer** of a network does. It multiplies its inputs by some numbers, its **weights**, and adds another, its **bias**. Here the prices are the weights, and the rent is the bias. The difference is that a network isn't given its weights and biases. It has to learn them, as in [line](../line/README.md).

## Rows as columns

`tensor_transpose` turns a matrix on its side, so that each row becomes a column:

```
prices, transposed [2,3]
     3.0000    4.0000    1.0000
     2.0000    5.0000    2.0000
```

It isn't the same as `tensor_reshape`, which keeps the numbers in order and only moves the ends of the rows.

The prices have a row for each stall this way, which doesn't suit `tensor_matmul`. `tensor_matmul_t` takes a row of both matrices, and gives the same answer as before:

```
sold x prices, again [2,2]
    32.0000   37.0000
    38.0000   41.0000
```

<!-- notes -->

## Which shapes fit

The two sizes in the middle have to be the same, and the two on the outside are the shape of the result:

| First | Second | Result |
| --- | --- | --- |
| `[2,3]` | `[3,2]` | `[2,2]` |
| `[2,3]` | `[3,1]` | `[2,1]` |
| `[64,784]` | `[784,10]` | `[64,10]` |
| `[2,3]` | `[2,3]` | They don't fit, as 3 isn't 2 |

If they don't fit, the library prints why, and the result is `NULL`:

```
tensor_matmul: need [n,k] x [k,m], or batches of them
```

The order matters too. `[2,3]` times `[3,2]` is `[2,2]`, but the other way around it's `[3,3]`.

The first can also be a **batch**, which is many matrices of the same shape: `[32,2,3]` times `[3,2]` is `[32,2,2]`.

## Why it's slow

Each number in the result needs as many multiplications as there are numbers in a row. The stall needs 2 × 3 × 2 = 12 for everything. A batch of 64 pictures with 784 dots, times a layer of 128, needs 64 × 784 × 128, which is more than 6 million. It's done again for each step of the training.

Nearly all the time that a network takes is spent here, so this is the operation which is worth making fast. The order in which the numbers are read makes a big difference, and so does doing several multiplications at once. A GPU does thousands of them: see [metal](../metal/README.md).

## How alike are two rows?

Multiplying two rows and adding up the results also says something about the rows. If they're large in the same places, the answer is large. If one is large where the other is small, or below zero, it's small.

That's a way to compare things which have been turned into numbers, and `tensor_matmul_t` does it for every pair of rows at once. It's how [attention](../names_attention/README.md) decides which letters to look at, and how [search](../search/README.md) finds the right paragraph.

## Gradients

How much would everything together change, if a price went up by 1? By as many as were sold of that fruit, over both days:

```
prices [3,2]
     3.0000    2.0000
     4.0000    5.0000
     1.0000    2.0000
  grad:
    11.0000   11.0000
     6.0000    6.0000
    13.0000   13.0000
```

Both stalls get the same gradients, as they're asked about the same sales. `g` is the gradient of the result, and `ᵀ` means transposed:

| Operation | Gradients |
| --- | --- |
| `matmul` A × B | A gets `g × Bᵀ`, and B gets `Aᵀ × g` |
| `matmul_t` A × Bᵀ | A gets `g × B`, and B gets `gᵀ × A` |
| `transpose` | `g`, transposed back again |

So the gradients of a matrix multiplication are two more of them. That's a large part of why training takes longer than using a network.

## What limits it

However many times you multiply by a matrix, you could always have done it with just one. If the stall's money was turned into another currency with a second `tensor_matmul`, it would be the same as putting the prices in that currency first. So a network of nothing but these layers can't do any more than one layer can.

It needs something in between which isn't only multiplying and adding. [xor](../xor/README.md) uses `tanh` for that.
