# Softmax

## What it does

Turns scores into chances, picks one of them, and learns from what happened.

[xor](../xor/README.md) answers with one number, between no and yes. Often there are more than two answers: which flower, which digit, or which word comes next. For those, a network gives a **score** to each of them. Here the scores are for tomorrow's weather: sun, cloud or rain.

There are four operations for it:

| Operation | What it does |
| --- | --- |
| `tensor_softmax` | Turns the scores into chances |
| `tensor_argmax` | Says which score is the highest |
| `tensor_sample` | Picks one at random, by its chance |
| `tensor_cross_entropy` | Says how wrong the scores were, once the answer is known |

## How to make it

In C, for your computer:

```bash
make softmax
```

In JavaScript, with [Node](https://nodejs.org). The library is compiled to WebAssembly for this, which needs [Emscripten](../../README.md#webassembly):

```bash
make softmax_node
```

Both print the same numbers. The programs are [main.c](main.c) and [main.js](main.js).

There's also a page where you can set the scores, [index.html](index.html). To build it, run `make web`, then open `build/web/softmax/index.html`.

## From scores to chances

```
                     sun   cloud    rain
scores             2.000   1.000  -1.000
chances            0.705   0.259   0.035
scores + 5         7.000   6.000   4.000
chances            0.705   0.259   0.035
the likeliest is sun
```

Scores can be any size, and below zero too. They're also called **logits**. Softmax turns them into chances, which are all above 0 and add up to 1. The highest score gets the largest chance.

Only the gaps between the scores matter. With 5 added to all of them, the chances are the same.

## Picking one

`tensor_argmax` always gives the same answer, the likeliest. `tensor_sample` picks at random, so sun is picked most often, but not every time. This is what a thousand picks look like:

```
picked, of 1000
temperature 0.0     1000       0       0
temperature 0.5      891     108       1
temperature 1.0      718     252      30
temperature 2.0      541     331     128
```

The scores are divided by the **temperature** first, which changes the gaps between them:

- **1** leaves them as they are. Sun has a chance of 0.705, and it was picked 718 times.
- **Below 1** makes the gaps larger, so the likeliest is picked even more often. At 0 it's always picked.
- **Above 1** makes the gaps smaller, so the others get more of a turn.

A network which writes picks each letter or word like this. Without it, it would write the same thing every time.

## Learning from what happened

The next day, the weather is known. The **loss** says how wrong the scores were, for each way it could have turned out:

```
it was      loss  gradients
sun        0.349  -0.295   0.259   0.035
cloud      1.349   0.705  -0.741   0.035
rain       3.349   0.705   0.259  -0.965
```

Sun was likely, so there's little to learn from a sunny day. Rain was a surprise, and has the largest loss. The gradients say how to change the scores of sun, cloud and rain, in that order. If it rained, the one for rain is below zero, so its score should go up. The other two should go down.

Here the scores start at 0, and learn from ten days:

```
10 days: 6 of sun, 3 of cloud, 1 of rain
step   0  loss 1.0986  chances 0.333 0.333 0.333
step   1  loss 0.9933  chances 0.426 0.316 0.258
step  10  loss 0.8999  chances 0.592 0.289 0.120
step 100  loss 0.8979  chances 0.600 0.300 0.100
```

The chances end up the same as how often each kind of weather came up. Nobody told it to count them. They're what makes the loss smallest.

<!-- notes -->

## How softmax works

Each score becomes `e` to the power of that score, with `e` about 2.718. That's never below zero, and grows quickly as the score does. Then each is divided by their total:

| | Score | `e` to that power | Divided by the total |
| --- | ---: | ---: | ---: |
| Sun | 2 | 7.389 | 0.705 |
| Cloud | 1 | 2.718 | 0.259 |
| Rain | −1 | 0.368 | 0.035 |
| Total | | 10.475 | 1 (before rounding) |

A score which is higher by 1 always has a chance that's 2.718 times as large, wherever the two scores are. Adding 5 to every score makes each of the powers 148 times larger, and the total too, so it cancels out.

With two answers, softmax is the same as a [sigmoid](../activations/README.md) of the gap between their scores.

## How the loss works

Cross-entropy only looks at the chance of what happened, and takes `−log` of it:

| Chance of what happened | Loss |
| ---: | ---: |
| 1 | 0 |
| 0.705 | 0.349 |
| 0.259 | 1.349 |
| 0.035 | 3.349 |
| 0 | No limit |

Being sure and right costs nothing. Being sure and wrong costs more and more, so it doesn't pay to say that anything is impossible.

A network which knows nothing gives the same chance to every answer. With three of them, the loss is `−log(1/3)`, or 1.0986, as in step 0 above. It's a useful number to compare the first loss of any training with.

The loss for the ten days stops falling at 0.8979, and can't reach 0. The weather isn't the same every day, and the model has nothing to tell the days apart.

Why not use the mean squared error, as in [line](../line/README.md)? It works, but it goes through the slope of the softmax on its way back, which is nearly flat when the network is sure. So it would learn least when it's sure and wrong.

## The gradients

The gradient of each score is very simple:

```
its chance − 1   if that's what happened
its chance       if it isn't
```

If it rained, that's 0.705 for sun, 0.259 for cloud, and 0.035 − 1 = −0.965 for rain. What the right answer gains, the others lose, so the three always add up to 0. When the chance of the right answer gets near 1, they all get near 0, and there's nothing left to learn.

This is why `tensor_cross_entropy` takes the scores, and not the chances. It does the softmax itself, and both steps together have this short answer. It also keeps clear of `log(0)`, when a chance is too small for a float32.

`tensor_argmax` and `tensor_sample` have no gradients. They give a choice, and not an amount, and a choice can't go up by a little.

## Many rows at once

The scores are a matrix, with a row for each answer that's wanted, and softmax works on each row by itself. The labels say which column was right, as whole numbers (int32): here 0 is sun, 1 is cloud and 2 is rain. The loss is the average over the rows.

The ten days are ten rows, and the thousand picks are a thousand. All of those rows are the same, as there's only one set of scores.

## What limits it

The scores here don't depend on anything, so every day has the same forecast. All it can learn is how often each kind of weather comes up. A real forecast would look at the clouds and the wind first, and give different scores each day. That's what a network is for: its last layer gives the scores, and softmax comes after it. [iris](../iris/README.md) does that for three kinds of flower, from their measurements.
