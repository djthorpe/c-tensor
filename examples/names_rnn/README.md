# Names, with a memory

Makes up names again, from the same data as [names](../names/README.md), but with a **recurrent neural network** (RNN). It reads one character at a time, and keeps a memory of what it has read.

```bash
make names_rnn
```

Network:

```
7200 training names, 800 test names, 22475 parameters
```

Training:

```
epoch  1  train loss 2.329  test loss 2.163
epoch  5  train loss 1.978  test loss 2.024
epoch 10  train loss 1.870  test loss 1.971
```

Inference after training, at three [temperatures](../names/README.md#temperature):

```
Temperature 0.5:
  laran charlee arnell dessalia burgie karita maryanne jaymea
  55% of 1000 are in the list of real names

Temperature 1.0:
  avil kiya loren dreanna stasa jami ricolee mugta
  15% of 1000 are in the list of real names

Temperature 1.5:
  latya sasayn viustio michal iamary marjvounne headal neenard
  6% of 1000 are in the list of real names
```

It takes about five seconds. The network in `names` sees three characters, and scored 2.056 on the same test names.

## The memory

In `names`, the network looks through a window. By the sixth letter it can't see how the name began, and making the window wider needs more weights.

An RNN has no window. It has a memory, which here is 128 numbers, called `h`. It starts as zeros, and each character turns it into a new memory, `h'`:

```
h' = tanh(x · wx + h · wh + bh)
```

- `x` is the character's row in the embedding table, as before
- `x · wx` is what the new character adds
- `h · wh` is what's kept from the old memory
- `tanh` keeps every number between -1 and 1, however long the name is

The prediction comes from the new memory alone: `h' · wy + by` gives the 27 logits.

Nobody decides what the 128 numbers should mean. As with the embeddings, they start out meaningless, and training finds something useful to keep in them.

## The same weights every time

This is the network reading "ann":

```mermaid
flowchart LR
    h0["h = 0"] --> s1["step"] -->|h| s2["step"] -->|h| s3["step"] -->|h| s4["step"]
    c1["."] --> s1
    c2["a"] --> s2
    c3["n"] --> s3
    c4["n"] --> s4
    s1 --> p1["a?"]
    s2 --> p2["n?"]
    s3 --> p3["n?"]
    s4 --> p4[".?"]
```

It's drawn as a line, but it's really a loop, going round once for each character:

```
h = 0
for each character:
    x = embedding[character]
    h' = tanh(x · wx + h · wh + bh)
    prediction = softmax(h' · wy + by)
    h = h'
```

The last line is what makes the network **recurrent**: the new memory, `h'`, becomes the `h` for the next step. What comes out of a step goes back into the same step next time. The networks in the earlier examples are **feedforward**: numbers go in at one end and out at the other, and nothing is kept for the next input.

Only two things going into a step change from one to the next: the character, `x`, and the memory, `h`. The weights stay as they are. They only change in training, when the optimiser updates them after a whole batch of names.

Here's the trained network going round the loop, with the first three of the 128 numbers in its memory:

| Step | Reads | Memory before | Memory after | Likeliest next |
| --- | --- | --- | --- | --- |
| 1 | `.` | 0, 0, 0, ... | -0.48, -0.30, 0.06, ... | `a` 11%, `j` 9%, `m` 8% |
| 2 | `a` | -0.48, -0.30, 0.06, ... | 0.91, 0.99, 0.91, ... | `l` 20%, `n` 19%, `r` 18% |
| 3 | `n` | 0.91, 0.99, 0.91, ... | -1.00, -0.82, 0.78, ... | `n` 25%, `g` 21%, `t` 16% |
| 4 | `n` | -1.00, -0.82, 0.78, ... | -1.00, 0.98, 1.00, ... | `a` 53%, `e` 18%, `i` 11% |

Each step's "after" is the next step's "before". Look at steps 3 and 4: both read `n`, with the same weights, so the only difference is the memory. That's enough to change the prediction. After "an" another `n` is the likeliest, but after "ann" it's a vowel, as in "anna" or "annie".

The filters in [conv](../conv/README.md) are used at every position in an image, and an RNN's weights are used at every position in a name. So:

- a longer name needs more steps, but no more weights
- what it learns about "n" in one place applies in every other

Most of the weights are in `wh`, as every number in the memory can affect every other:

| | Shape | Parameters |
| --- | --- | --- |
| `embedding` | 27 × 16 | 432 |
| `wx` | 16 × 128 | 2,048 |
| `wh` | 128 × 128 | 16,384 |
| `bh` | 128 | 128 |
| `wy` | 128 × 27 | 3,456 |
| `by` | 27 | 27 |

## Backpropagation through time

How do you train weights which are used many times over? The same way as any others: `tensor_backward` doesn't need to know that there's a loop.

The loop in `rnn_loss` calls `rnn_step` once for each character, and every operation records its inputs. At the end there's one long graph, as in the diagram, and `tensor_backward` walks back through it: from the last character to the first.

On the way it reaches `wh` once for every step. Each time it *adds* to the gradient, with the same `+=` used everywhere else in the library. The total says how to change `wh` to suit all of the steps together.

This has a grand name, **backpropagation through time**, but it's ordinary backpropagation on a graph which happens to be made by a loop.

## Names of different lengths

Training on a single batch of names is quicker than one name at a time, but names aren't all the same length. `names_batch` makes each name a column, and pads the short ones. This one is a batch of two, "al" and "bob":

| Position | Sees | Should predict |
| --- | --- | --- |
| 0 | `.` `.` | `a` `b` |
| 1 | `a` `b` | `l` `o` |
| 2 | `l` `o` | `.` `b` |
| 3 | `.` `b` | *nothing* `.` |

- A row is one position in every name, which is what a step needs. Rows sit together in memory, so `tensor_slice` takes one without copying it.
- "al" has ended by position 3. Its label there is `TENSOR_IGNORE`, and `tensor_cross_entropy` leaves it out of the loss, so it has no effect on the weights.

## Is it better?

Yes, but it isn't quite a fair fight, as this network has twice as many weights. Here are both kinds in several sizes. The loss is on 800 of the training names, kept aside for this:

| Network | Parameters | Loss |
| --- | --- | --- |
| Window of 3 (used in `names`) | 10,187 | 2.063 |
| Window of 4 | 12,235 | 2.043 |
| Window of 6 | 16,331 | 2.012 |
| Memory of 64 | 7,371 | 2.043 |
| **Memory of 128** (used here) | 22,475 | 2.007 |

The smaller memory matches a window of 4 with far fewer weights. But the bigger one only just beats a window of 6, although it can use the whole name. Why doesn't it do better?

## What limits it

Part of the answer is that it's hard to teach an RNN to remember. Take names of eight letters, and look only at the last prediction: that the name ends there. How much does the memory at each earlier step get to hear about it? The program measures the size of the gradient arriving there, compared with the last step:

```
Gradient reaching the memory, from the last prediction in 82 names of 8 letters:
                  untrained   trained
  0 steps back       100.0%    100.0%
  1 step back         62.3%     77.6%
  2 steps back        39.2%     58.5%
  3 steps back        24.4%     47.4%
  4 steps back        15.3%     38.0%
  5 steps back        10.2%     31.1%
  6 steps back         6.6%     24.9%
  7 steps back         4.3%     18.6%
  8 steps back         2.7%     15.4%
```

Going back one step multiplies the gradient by the slope of `tanh`, which is never more than 1, and by `wh`. Here, each step loses about a third of it before training, and around a fifth afterwards. Do that over and over, and little is left.

These are the same **vanishing gradients** as in the stacked sigmoid layers of [optimisers](../optimisers/README.md). An RNN is as deep as its input is long, so it suffers badly from them. The network *could* remember the first letter, but the message saying it would have been useful arrives very faint, and is drowned out by what the recent letters have to say.

Names are short, so it gets by. Over a sentence of 100 characters, losing a fifth at each step would leave less than a billionth.

The trouble is that the whole memory is rewritten at every step. A [**GRU**](../names_gru/README.md) learns when to leave parts of it alone, which gives the gradient an easier way back.

The program exits with a failure unless the test loss beats the letter-frequency guess by at least 0.5.
