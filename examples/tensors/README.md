# Tensors

## What it does

Adds up the sales of a fruit stall, to show what a tensor is and the simplest things to do with one. Nothing is learned here, but every network is made of operations like these.

A **tensor** is a block of numbers. This one has a row for each of two days, and a column for each kind of fruit:

| Morning | Apples | Pears | Plums |
| --- | ---: | ---: | ---: |
| Saturday | 5 | 2 | 8 |
| Sunday | 3 | 4 | 6 |

Its **shape** is `[2,3]`: two rows of three. One row alone has the shape `[3]`, and a single number has the shape `[]`. There can be more than two sizes: 100 small pictures, each with 28 rows of 28 dots, are `[100,28,28]`.

The library only knows the numbers and the shape. What the rows and columns mean is up to you.

There are seven operations here:

| Operation | What it does |
| --- | --- |
| `tensor_add` | Adds each number to the one in the same place in another tensor |
| `tensor_sub` | Subtracts, in the same way |
| `tensor_mul` | Multiplies, in the same way |
| `tensor_sum` | Adds up all of the numbers |
| `tensor_mean` | Works out their average |
| `tensor_slice` | Takes some of the rows |
| `tensor_reshape` | Gives the same numbers another shape |

## How to make it

In C, for your computer:

```bash
make tensors
```

In JavaScript, with [Node](https://nodejs.org). The library is compiled to WebAssembly for this, which needs [Emscripten](../../README.md#webassembly):

```bash
make tensors_node
```

Both print the same numbers. The programs are [main.c](main.c) and [main.js](main.js).

There's also a page where you can change the numbers, [index.html](index.html). To build it, run `make web`, then open `build/web/tensors/index.html`.

## One number at a time

`tensor_add` adds each number to the one in the same place in another tensor. Here's the morning, and then the morning and the afternoon together:

```
morning [2,3]
     5.0000    2.0000    8.0000
     3.0000    4.0000    6.0000

morning + afternoon [2,3]
     6.0000    2.0000   10.0000
     5.0000    5.0000    6.0000
```

`tensor_sub` subtracts in the same way. It takes off the fruit which was returned:

```
less what was returned [2,3]
     6.0000    1.0000   10.0000
     5.0000    5.0000    3.0000
```

## A smaller tensor

`tensor_mul` multiplies. There are only three prices, 3, 4 and 1, so their shape is `[3]`. They're used for each row:

```
sold x price [2,3]
    18.0000    4.0000   10.0000
    15.0000   20.0000    3.0000
```

Using a smaller tensor again and again is called **broadcasting**. It works for `tensor_add` and `tensor_sub` too.

## All of the numbers together

`tensor_sum` adds up every number, and `tensor_mean` is their average: the sum, divided by how many there are. Either way, one number is left:

```
sum []
    70.0000

mean []
    11.6667
```

## The same numbers, seen in another way

`tensor_slice` is some of the rows. This is one row, starting from row 1. Rows are counted from 0, so that's the second day:

```
the second day [1,3]
     5.0000    5.0000    3.0000
```

`tensor_reshape` gives the same numbers another shape. It reads them in order, along each row:

```
reshaped [3,2]
     6.0000    1.0000
    10.0000    5.0000
     5.0000    3.0000
```

Here that has mixed up the days and the fruit, so it isn't useful. It's for when the shape is all that's wrong, such as turning a picture of 28 rows of 28 dots into one row of 784.

<!-- notes -->

## Which shapes fit

For `tensor_add`, `tensor_sub` and `tensor_mul`, the second tensor has the same shape as the first, or the same as the end of it:

| First | Second | Does it fit? |
| --- | --- | --- |
| `[2,3]` | `[2,3]` | Yes |
| `[2,3]` | `[3]` | Yes, once for each row |
| `[2,3]` | `[2]` | No, as a row has 3 numbers |
| `[100,28,28]` | `[28,28]` | Yes, once for each picture |

If they don't fit, the library prints why, and the result is `NULL`:

```
tensor_binary: shapes don't match
```

`tensor_reshape` needs a shape with as many numbers as before: `[2,3]` can be `[3,2]` or `[6]`, but not `[4]`.

## In memory

A computer's memory is one long line, so the rows are stored one after the other:

```
5 2 8 3 4 6
```

The shape says where each row ends. That's why `tensor_slice` and `tensor_reshape` are quick: they copy nothing. The result is a **view**, which looks at the same memory with another shape. If you change a number in a view, it changes in the original too.

The other operations make new numbers. They go in a **pool**, a block of memory which is made at the start. A network makes many tensors for each step of its training, and it's faster to empty a whole pool than to free them one by one.

## Gradients

How much would the total change if apples cost 1 more? The stall sold 6 on one day and 5 on the other, so it would be 11 more. That's the **gradient** of the total for that price.

`tensor_param` marks a tensor as one which needs gradients, and `tensor_backward` works them out:

```
price [3]
     3.0000    4.0000    1.0000
  grad:
    11.0000    6.0000   13.0000
```

It works backwards from the total. Each operation takes the gradient of its result, `g`, and turns it into gradients for what it was made from:

| Operation | Gradients |
| --- | --- |
| `add` a + b | a and b both get `g` |
| `sub` a − b | a gets `g`, and b gets `−g` |
| `mul` a × b | a gets `b × g`, and b gets `a × g` |
| `sum` | each number gets `g` |
| `mean` of N numbers | each number gets `g / N` |
| `slice` and `reshape` | the gradients are views too, so there's nothing to do |

When a smaller tensor is used for several rows, its gradients from all of them are added up. For apples, that's 6 + 5.

This is how a network learns. Its weights take the place of the prices, and the number at the end says how wrong it is. The gradients say which way to change each weight to make that smaller.

## What limits it

The stall has one total for both days. To get one for each day, it would have to multiply by the prices, then add up each row, and there's no operation here for that second part. Multiplying and adding along rows is most of the work in a network, so it has an operation of its own: see [matmul](../matmul/README.md).
