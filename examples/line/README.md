# A line

## What it does

Learns the line that's closest to some points, with one weight and one bias. Something which learns to give answers is called a **model**, and this is about the smallest there is. A network is a larger one.

The points are the height of a plant, measured each week:

| Week | Height |
| ---: | ---: |
| 0 | 2.1 cm |
| 1 | 2.4 cm |
| 2 | 3.2 cm |
| 3 | 3.3 cm |
| 4 | 4.1 cm |

They aren't quite on a line, as plants and rulers aren't perfect. The line which comes closest says how the plant is growing, and how tall it might be later.

Working out the line only takes `tensor_mul` and `tensor_add`, from [tensors](../tensors/README.md). There are four more operations, for learning it:

| Operation | What it does |
| --- | --- |
| `tensor_param` | Marks the weight and the bias as numbers to be learned |
| `tensor_mse` | Says how far off the answers are, as one number |
| `tensor_backward` | Works out which way to change the weight and the bias, to make that number smaller |
| `tensor_sgd` | Changes them, by a small step |

## How to make it

In C, for your computer:

```bash
make line
```

In JavaScript, with [Node](https://nodejs.org). The library is compiled to WebAssembly for this, which needs [Emscripten](../../README.md#webassembly):

```bash
make line_node
```

Both print the same numbers. The C program is [main.c](main.c). In JavaScript, the model is in [line.js](line.js), with the same calls to the library, and [main.js](main.js) trains it.

There's also a page where you can move the points, [index.html](index.html). To build it, run `make web`, then open `build/web/line/index.html`.

## The model

```
height = week × weight + bias
```

- The **weight** is what the input is multiplied by. Here it's how much the plant grows in a week: how steep the line is.
- The **bias** is added afterwards, whatever the input is. Here it's the height in week 0: how high up the line starts.

At school this is often written `y = mx + c`, where `m` is the weight and `c` is the bias. There, `m` is called the gradient of the line. In machine learning, a **gradient** is something else: how much the loss changes when a number does. The weight has one, and so does the bias.

Every network has these two, only more of them. GPT-2 has 124 million.

## Training

Both start at 0, so the first line is flat and the answers are all wrong. Then it takes 100 small steps:

```
step   0  loss 9.6220  weight 0.000  bias 0.000  gradients -14.040 -6.040
step   1  loss 1.8459  weight 1.404  bias 0.604  gradients 5.224 0.784
step   2  loss 0.8628  weight 0.882  bias 0.526  gradients -1.358 -1.462
step  10  loss 0.2922  weight 0.805  bias 1.141  gradients 0.188 -0.537
step  20  loss 0.1005  weight 0.660  bias 1.554  gradients 0.102 -0.290
step  50  loss 0.0234  weight 0.517  bias 1.963  gradients 0.016 -0.046
step 100  loss 0.0214  weight 0.491  bias 2.036  gradients 0.001 -0.002
in week 10: 6.95 cm
```

- The **loss** is how far the model's answers are from the measurements, as one number. Training makes it smaller.
- The **gradients** are for the weight, and then the bias. Each says how the loss changes if that number goes up. The first two are below zero, so a larger weight and a larger bias would both make it smaller.

So the plant was about 2 cm tall, and grows about half a centimetre each week. In week 10 it should be about 7 cm, if it goes on like this.

The loss doesn't reach 0, as no line goes through all five points.

### Without a bias

A line with no bias has to go through 0 in week 0, as anything multiplied by 0 is 0. The best it can do is to be too steep:

```
without a bias
step   0  loss 9.6220  weight 0.000  bias 0.000  gradients -14.040 0.000
step   1  loss 1.7371  weight 1.404  bias 0.000  gradients 2.808 0.000
step   2  loss 1.4217  weight 1.123  bias 0.000  gradients -0.562 0.000
step  10  loss 1.4086  weight 1.170  bias 0.000  gradients -0.000 0.000
step  20  loss 1.4086  weight 1.170  bias 0.000  gradients -0.000 0.000
step  50  loss 1.4086  weight 1.170  bias 0.000  gradients -0.000 0.000
step 100  loss 1.4086  weight 1.170  bias 0.000  gradients -0.000 0.000
in week 10: 11.70 cm
```

The gradient is 0 from step 10, so it has finished learning, and it's still wrong. More training can't help: it's missing the bias.

<!-- notes -->

## The loss

For each week there are two heights: the one which was **measured**, and the one which the model **says**, with its weight and bias as they are. The difference between them is the **error**:

```
error = what it says − what was measured
```

Here it is for each point, before any training and after 100 steps:

| Week | Measured | Says at first | Error | Says after training | Error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.1 | 0.00 | −2.10 | 2.04 | −0.06 |
| 1 | 2.4 | 0.00 | −2.40 | 2.53 | 0.13 |
| 2 | 3.2 | 0.00 | −3.20 | 3.02 | −0.18 |
| 3 | 3.3 | 0.00 | −3.30 | 3.51 | 0.21 |
| 4 | 4.1 | 0.00 | −4.10 | 4.00 | −0.10 |

The **loss** turns all of the errors into one number, which says how wrong the model is. The closer it is to 0, the closer the answers are to the measurements. Training only has to make that one number smaller.

The errors can't just be added up, as one above zero and one below would cancel out, and the model would seem to be right. So each error is multiplied by itself first, which is never below zero. The loss is the average of those, called the **mean squared error**, and it's what `tensor_mse` works out. At the start:

```
(2.1² + 2.4² + 3.2² + 3.3² + 4.1²) / 5 = 9.622
```

After training, it's 0.0214. Squaring also makes large errors matter more: one answer which is off by 2 cm is worse than two which are off by 1 cm.

There are other ways to measure how wrong a model is, for other kinds of answer. What they share is that they compare what it says with what's known to be right.

## The gradients

The loss says how wrong the model is, but not what to do about it. For that, ask what would happen to the loss if the weight was a little larger. At the start, with the weight at 0, the loss is 9.6220. With the weight at 0.01, it would be 9.4822:

```
(9.4822 − 9.6220) / 0.01 = −13.98
```

So the loss falls about 14 times as fast as the weight goes up. That's the gradient: how much the loss changes, for each bit that the weight does. The smaller the change that's tried, the closer this gets to the exact answer, −14.04.

Trying a small change for every weight would work, but it means running the model again for each one. GPT-2 would need 124 million runs for every step. There's a way to get all of the exact answers at once, by following how the weight reaches the loss:

```
weight → what it says → error → error² → loss
```

Take each arrow by itself, and ask how much the right side changes when the left side goes up by a little:

| From | To | Changes by |
| --- | --- | --- |
| Weight | What it says | `week` times as much, as they're multiplied together |
| What it says | Error | The same amount, as the measurement stays as it is |
| Error | Error² | `2 × error` times as much: from 3 to 3.01, the square goes from 9 to 9.06, which is 6 times as much |
| Error² | Loss | A fifth as much, as it's the average of five points |

Multiply them together, and that's the gradient for one point: `week × 2 × error / 5`. This is called the **chain rule**. Every point adds to the loss, so add up all five. The bias is the same without the week, as it's added and not multiplied. At the start:

| Week | Error | 2 × error | 2 × error × week |
| ---: | ---: | ---: | ---: |
| 0 | −2.1 | −4.2 | 0 |
| 1 | −2.4 | −4.8 | −4.8 |
| 2 | −3.2 | −6.4 | −12.8 |
| 3 | −3.3 | −6.6 | −19.8 |
| 4 | −4.1 | −8.2 | −32.8 |
| **Sum / 5** | | **−6.04** for the bias | **−14.04** for the weight |

Those are the two gradients which the program prints in step 0. The later weeks count for more in the weight's, as a steeper line changes them more. In week 0 it changes nothing.

`tensor_backward` does this for any network. Each operation knows its own arrow, and it goes through them backwards, from the loss to the weights, multiplying as it goes. One pass gives the gradient of every weight.

## A step

The gradient says which way makes the loss larger, so a step goes the other way. This is called **gradient descent**, like walking downhill by feeling which way the ground slopes.

`tensor_sgd` does it. Its name is short for **stochastic gradient descent**. Stochastic means random: with a lot of data, each step only looks at a few examples, picked at random, as that's much quicker. There are only five points here, so every step uses them all.

It takes the gradient, multiplies it by the **learning rate**, and subtracts that. The learning rate is a number which you choose, to say how large the steps are. Here it's 0.1, so the first step for the weight is:

```
0 − 0.1 × −14.04 = 1.404
```

That's too far. The best weight is 0.49, and the gradient in step 1 is above zero, so the next step goes back. The steps get smaller as the gradients do.

### Where the learning rate comes from

The weight and the bias are learned, but the learning rate isn't. You choose it before the training starts, and the number of steps too. Numbers like these are called **hyperparameters**.

Nothing says what the best one is, as it depends on the model and its data. The usual way is to try a few, and compare the losses. That's where the 0.1 here comes from:

| Learning rate | Step 10 | Step 100 |
| ---: | ---: | ---: |
| 0.02 | 0.7677 | 0.1054 |
| 0.05 | 0.5273 | 0.0236 |
| 0.1 | 0.2922 | 0.0214 |
| 0.15 | 10.8451 | 69.6449 |

If it's too small, learning is slow. If it's too large, each step goes so far past the best weight that it ends up further away than it was, and the loss grows. Try 0.15 in the demo.

Later examples make the choice easier. [optimisers](../optimisers/README.md) has Adam, which rarely needs much tuning, and [names_attention](../names_attention/README.md#a-falling-learning-rate) starts with large steps and makes them smaller as it goes.

There's a formula for the best line, with no training at all. Networks with more layers have no such formula, and this way works for them too.

## What limits it

It can only draw a straight line. A plant doesn't grow by the same amount every week: it might be moved, or get more sunlight or food, and then it grows faster. The line would have to bend there, and no weight and bias can make it do that.

More of them don't help on their own, as a line added to a line is another line. A network which bends needs something else between its layers, such as a **sigmoid**, which turns a straight line into a curve like an S. See [activations](../activations/README.md).
