# Names, with attention

Makes up names with **attention**. The network has no memory. Instead it keeps every letter it has read, and for each prediction it looks back at whichever ones matter.

```bash
make names_attention
```

It takes about 12 seconds.

Network:

```
2 layers of 2 heads, 28 wide, 21363 parameters
```

Training:

```
epoch  1  train loss 2.371  test loss 2.249
epoch  5  train loss 2.079  test loss 2.058
epoch 10  train loss 1.963  test loss 2.000
epoch 15  train loss 1.874  test loss 1.960
epoch 20  train loss 1.794  test loss 1.943
```

Inference after training, at three [temperatures](../names/README.md#temperature):

```
Temperature 0.5:
  lorie shaniqua arlem candie rachel antonia kristine bernell
  54% of 1000 are in the list of real names

Temperature 1.0:
  tenelle finton bentonla maryl littia kassaun tandrio myraell
  16% of 1000 are in the list of real names

Temperature 1.5:
  janneela clawyne micees dangetw bhrey gunt kerstionon meraigay
  7% of 1000 are in the list of real names
```

Your numbers may be slightly different. Compilers round in different ways, and small differences grow during training.

## What is attention?

Attention lets a network look back at everything it has read, and choose what matters for the next prediction.

The networks in [names_rnn](../names_rnn/README.md) and [names_gru](../names_gru/README.md) read a name one letter at a time, and squeeze everything into a memory. Whatever doesn't fit, or didn't seem useful at the time, is gone.

With attention, nothing is thrown away. Each letter has a **position** in the name, and at each position the network predicts the letter after it. That was a step in the RNN, but steps have to be taken in order, as each one needs the memory from the one before. Positions don't wait for each other.

Each position works out three things from its own letter, by multiplying by three sets of weights:

- a **query**: what am I looking for?
- a **key**: what do I have?
- a **value**: what do I say, if someone looks at me?

It's a bit like searching a library. Your query is compared with the key on every book's spine, and what you read is the value inside. But instead of choosing one book, you read a mixture of them all, mostly the ones which match best:

```
scores = query · key / √d, for every position
shares = softmax(scores)
result = shares · values
```

1. Multiplying a query by a key, number by number, and adding up gives one score. The more alike they are, the higher the score. It's then divided by √d, where `d` is how many numbers there are in a query: [why](#why-divide-by-d) is below.
2. Softmax turns the scores into shares which add up to 1, as it does for the probabilities of the next letter.
3. The result is the values mixed together in those shares.

Nobody says what to look for. The three sets of weights start random, and training finds queries and keys which help to predict the next letter.

In the code, `tensor_matmul` works out all of this at once, for every position in every name. There's no loop over the letters, as there was in the RNN. That matters a lot for big networks: a GPU can work on every word of a page at the same time, where an RNN has to wait for each word before it can start the next.

### Why divide by √d?

A score adds up `d` numbers, so the longer the queries and keys are, the larger the scores get. Some of the numbers are above zero and some below, and they partly cancel out, so the scores grow with √d and not with `d`.

Softmax is sensitive to that. With large scores, nearly all of the share goes to one position. Here random queries look at 8 random keys each, so there's no reason to prefer any of them:

| Numbers in each, `d` | Typical score | Largest share | Largest share, after dividing by √d |
| --- | --- | --- | --- |
| 14 (used here) | 3.7 | 74% | 36% |
| 64 (GPT-2 small) | 8.0 | 88% | 36% |
| 256 | 16.0 | 94% | 36% |

Without dividing, a new network starts by looking at almost only one position, chosen by chance. And when one share is close to 100%, changing the scores a little makes hardly any difference to it, so training has little to go on. After dividing, the size of the scores is the same for any `d`, and it starts by looking at several.

For this small network it helps a little. Over three runs, the test loss ends at 1.953 with it, and 1.983 without.

It's the same sum as for [temperature](../names/README.md#temperature), which also divides scores before softmax. Here the number isn't a choice, as it comes from the size of the queries.

## Heads

So far, each position asks one question and gets one answer. That's a problem if it needs two things.

For example, the network is part of the way through the name "christina". It has read the first five letters, and has to predict the sixth:

```
position   1   2   3   4   5   6
letter     c   h   r   i   s   ?
```

- `s`, at position 5, is the letter it has just read. This is the position asking the question.
- `i` and `r`, at positions 4 and 3, are earlier letters it can look back at. Suppose that both would help.
- `t`, at position 6, is the right answer. The network can't see it yet.

With one question, position 5 has to split its attention between the `i` and the `r`, and gets back a blend of their two values:

```mermaid
flowchart LR
    q["position 5 (s)<br/>asks one question"] -->|"50%"| i["value from<br/>position 4 (i)"] --> b(("+"))
    q -->|"50%"| r["value from<br/>position 3 (r)"] --> b
    b --> o["one answer:<br/>i and r blended"]
```

So the network does it twice, side by side. Each one is called a **head**, and has its own weights for the queries, keys and values. Now position 5 can ask two questions, and the answers are kept apart:

```mermaid
flowchart LR
    q1["position 5 (s)<br/>asks head 1"] -->|"mostly"| i["value from position 4 (i)<br/>14 numbers"] --> o["both answers, side by side<br/>28 numbers"]
    q2["position 5 (s)<br/>asks head 2"] -->|"mostly"| r["value from position 3 (r)<br/>14 numbers"] --> o
```

Nobody tells the heads what to look for. They start with different random weights, and training finds a use for each. "Head 1" and "head 2" are only numbers to tell them apart.

Why two? It's a choice, like the width. More heads can ask more questions, but the 28 numbers are shared out between them, so each answer is smaller. The number of parameters stays the same. These are averages over three runs, on names kept aside from the training list:

| Heads | Numbers each | Loss |
| --- | --- | --- |
| 1 | 28 | 1.984 |
| **2** (used here) | 14 | 1.986 |
| 4 | 7 | 1.996 |

For names, one head would do just as well: they're short, and there isn't much to ask. There are two here to show how it works. Bigger networks, reading whole pages, use many more: GPT-2 small has 12.

This is the trained network reading "christina", with a table for each head. Each row shows how it shares out its attention after reading the letter on the left. The `.` is position 0, which marks the start of the name:

```
  head 1    .    c    h    r    i    s    t    i    n    a
       . 100%
       c  95%   5%
       h  43%  43%  14%
       r  84%   4%  11%   1%
       i   4%  47%   2%  48%   0%
       s   0%   0%   1%   4%  86%   8%
       t   0%   0%   0%   0%   0%  30%  69%
       i   0%   0%   0%   0%   0%  67%  33%   0%
       n   0%   0%   0%   0%   0%   5%  23%  15%  57%
       a   0%   0%   0%   0%   0%  22%  28%   0%  38%  12%

  head 2    .    c    h    r    i    s    t    i    n    a
       . 100%
       c   0% 100%
       h   6%  77%  17%
       r   2%  11%  84%   4%
       i 100%   0%   0%   0%   0%
       s   0%  17%  11%  69%   0%   3%
       t   0%  22%  31%  21%  25%   1%   0%
       i  81%   1%  11%   7%   0%   0%   0%   0%
       n  16%  20%   6%  35%   4%  18%   1%   0%   0%
       a   0%  12%  25%   2%   1%   1%  11%  27%  22%   0%
```

Take the row for `s`, when it has read "chris". Head 1 looks mostly at the `i` just before it. Head 2 looks mostly at the `r`, two letters back. The RNN would need to have kept the `r` in its memory through `i` and `s`. Here it's simply looked up.

The empty half of each table is the **mask**. While training, the whole name is there from the start, and without a mask the network could cheat by looking at the letter it's supposed to predict. The scores for later positions are set to minus infinity, which softmax turns into a share of exactly 0.

## The whole network

A network built around attention like this one is called a **transformer**. It's the kind behind GPT:

```mermaid
flowchart TB
    c["letters"] --> e["embedding<br/>[27,28]"] --> p1(("+"))
    n["positions"] --> f["embedding<br/>[16,28]"] --> p1
    p1 --> n1["normalise"] --> a["attention<br/>2 heads"] --> p2(("+"))
    p1 --> p2
    p2 --> n2["normalise"] --> t["think<br/>28→112→28"] --> p3(("+"))
    p2 --> p3
    p3 --> m["the same again, with its own weights"] --> n3["normalise"] --> l["linear 28→27"] --> z["27 logits"]
```

Four things here are new:

- **Positions.** Attention only compares queries with keys, so by itself it can't tell "an" from "na". So each position has a row of trainable numbers, like each letter does, and the two are added. Without them, the loss on the kept-aside names below goes up from 1.986 to 2.009.
- **Thinking.** Attention only gathers information. Then each position goes through two ordinary linear layers by itself, as in [mnist](../mnist/README.md), to do something with it.
- **Adding, not replacing.** Each step's result is *added* to what was there. If a step has nothing to contribute, it can add almost nothing. Going backwards, the gradient passes through a `+` untouched, so it reaches the first layer without fading. This is called a **residual connection**.
- **Normalising.** With so much adding, the numbers could grow from layer to layer. `tensor_layernorm` brings each row back to a mean of 0 and a variance of 1, as in [norm](../norm/README.md). Then a trainable scale and shift let the network choose another size if that's better.

| | Parameters |
| --- | --- |
| Letters and positions | 1,204 |
| Attention, in two layers | 6,272 |
| Thinking, in two layers | 12,824 |
| Normalising | 280 |
| Last linear layer | 783 |

## A falling learning rate

The learning rate starts at 0.006 and goes down in a straight line, to reach zero at the end of the last epoch. Big steps get the network most of the way quickly, but they keep jumping past the best weights. Smaller steps let it settle. Language models are trained this way too.

## Is it better?

Not on names. Its test loss of 1.943 is lower than the GRU's 1.964, but much of that comes from the falling learning rate, which helps the others as well. These are averages over three runs, all with a falling learning rate. The loss is on 800 of the training names, kept aside for this:

| Network | Parameters | Loss |
| --- | --- | --- |
| RNN, memory of 128 | 22,475 | 1.979 |
| GRU, memory of 72 | 21,627 | 1.972 |
| **Attention, 28 wide** (used here) | 21,363 | 1.986 |
| Attention, 64 wide | 104,091 | 1.972 |

That's a draw. A name has about six letters, and the next one depends mostly on the last few. A memory of 72 numbers is plenty for that, so being able to look back at everything doesn't gain much.

An RNN also starts with a good guess built in: that recent letters matter most. A transformer has to learn even that from the data, and 7,200 names isn't a lot to learn from. With billions of words, and whole pages to look back over, it's the transformer which wins.

## Does the gradient get back?

This is the measurement from `names_rnn` and `names_gru`, for what reaches each position from the last prediction:

```
                  untrained   trained
  0 steps back       100.0%    100.0%
  1 step back         38.7%     79.1%
  2 steps back        30.4%     57.6%
  3 steps back        45.7%     56.9%
  4 steps back        48.2%     30.0%
  5 steps back        36.1%     27.3%
  6 steps back        53.8%     29.2%
  7 steps back        49.6%     24.4%
  8 steps back        66.7%     44.8%
```

In the RNN, less got through with every step back: 2.7% was left after eight steps before training, and 15.4% after. Here it doesn't fade with distance, because the last position is connected straight to every other one. Eight steps back is as close as one. After training the numbers still go down at first, and up again at the end, but now that shows what the network finds *useful*, not what it can reach.

## From here to GPT

GPT-2 is this network with a few details changed, and much more of everything:

| | Here | GPT-2 small |
| --- | --- | --- |
| Reads | letters | tokens: whole words, or pieces of them |
| Choices for what comes next | 27 | 50,257 |
| Furthest it can look back | 16 | 1,024 |
| Layers | 2 | 12 |
| Heads | 2 | 12 |
| Width | 28 | 768 |
| Parameters | 21,363 | 124 million |

### From letters to tokens

Nothing in the network knows that it's reading letters. Each one is only a number from 0 to 26, which picks a row of the embedding. Those numbers could stand for anything, and the general name for them is **tokens**.

This example has 27 tokens: 26 letters, and a marker for the start and end of a name. Language models use pieces of words:

- A common word is one token. A rare one is split into several: "unlearnable" might be `un`, `learn` and `able`.
- With letters, a page would have several times as many positions, and attention would take far longer.
- With whole words, there would be too many to list, and none for a new name or a spelling mistake.

With more tokens, the embedding has more rows and the last layer has more outputs. Everything in between works the same way.

### Generating text

GPT writes in the same way as this example makes up names:

1. Read all the tokens so far, and work out a probability for each possible next token.
2. Pick one at random, using those probabilities. This is called **sampling**, and the [temperature](../names/README.md#temperature) decides how adventurous it is.
3. Add it to the end, and go back to the first step, until the token picked is the one which marks the end.

So a language model writes one token at a time, which is why you often see a chatbot's answer appear piece by piece.

### Where it came from

Attention was first added to [translation networks](../names_gru/README.md#how-translation-works), so that the decoder could look back at every word of the sentence. In 2017 a paper called [Attention Is All You Need](https://arxiv.org/abs/1706.03762) removed the recurrent part and kept only the attention. That was the first transformer.

## What limits it

- Every position looks at every one before it, so a text twice as long takes four times the work for attention. That's why there's a limit on how much a language model can read at once.
- With no memory, `generate` reads the whole name again for every new letter. Real ones save the keys and values from earlier positions, so that only the new one has to be worked out.
- A bigger network needs a faster computer. Nearly all the work is in `tensor_matmul`, which is what [a GPU is good at](../metal/README.md).
- Every part of the transformer is written out by hand, which makes it hard to change or to make larger. [names_gpt](../names_gpt/README.md) builds the same network from layers.

The program exits with a failure unless the test loss beats the letter-frequency guess by at least 0.5.
