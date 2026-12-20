# Books, with a GPT

This example puts the last few together. It trains a [GPT](../names_gpt/README.md) to read and write [tokens](../tokens/README.md), using the [GPU](../metal/README.md). It learns from nine books by Shakespeare, Dickens, Austen and the Brontës, and then it can carry on from anything you write.

```bash
make CTENSOR_METAL=ON books_gpt
```

The first time, it trains the network, which takes about 10 minutes on an M4 Max, or about 5 hours without the GPU. After that it uses the saved one. To choose how the text starts:

```bash
make CTENSOR_METAL=ON books_gpt PROMPT="Once upon a time"
```

Network:

```
  tokens   4096 of 256, up to 128 at once
  dropout  0.1
  transformer 256, 4 heads
  dropout  0.1
  transformer 256, 4 heads
  dropout  0.1
  transformer 256, 4 heads
  dropout  0.1
  transformer 256, 4 heads
  dropout  0.1
  layernorm 256
  linear   256 -> 4096
  5289472 parameters
```

Training:

```
step  1600   1.9 minutes  train loss 4.790  test loss 4.680  perplexity 108
step  3200   3.8 minutes  train loss 4.267  test loss 4.339  perplexity 77
step  4800   5.7 minutes  train loss 4.030  test loss 4.166  perplexity 64
step  6400   7.5 minutes  train loss 3.885  test loss 4.074  perplexity 59
step  8000   9.4 minutes  train loss 3.839  test loss 4.049  perplexity 57
```

Inference after training, carrying on from "It was a dark night, and":

> It was a dark night, and a young man when I had run on, again, and looked up in the drawing-room, and came to look at the back. She took my way, and sat down again at the room, and walked up, saying, shown on the table, with a ragged and a little of his table, as if to find a cold combination of its costs, under the bottom of the staircase, and kept round the door, and looking at me again more.
>
> And, as I could tell she was to see me, and I was rather interested.

Your numbers may be slightly different, as compilers and GPUs round in different ways.

## Turning books into training examples

The books are one long row of 3.5 million tokens. The network can't read them all at once, so each example is a piece of 128 tokens, from a random place in the books. The answers are the same text, one token later:

| Position | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| **Reads** | It | was | the | best | of |
| **Guesses** | was | the | best | of | times |

At position 3, for example, it has read "It was the", and has to guess "best".

So one piece gives 128 guesses to learn from, not just one. At each position, the network can only look back, so it never sees the answer. Every step of training uses 16 pieces, which makes 2,048 guesses.

The last tenth of each book is kept back for testing. The network never trains on it.

## Perplexity: how unsure is it?

The network doesn't give one answer. It gives every token a chance of coming next, and the chances add up to 1. A good network gives a high chance to the token which really does come next.

The **loss** measures that, as it did for names. For one guess it's `-log(chance)`, where `chance` is what the network gave to the right token. The loss for a whole text is the average over all its guesses.

But it's hard to picture what a loss of 4.049 means. **Perplexity** is the same thing, turned into a number which is easier to understand:

```
perplexity = e ^ loss
```

It tells you how many tokens the network is choosing between, if they were all equally likely. Suppose that it gives the right token this chance every time:

| Chance for the right token | Loss | Perplexity | It's as unsure as |
| --- | --- | --- | --- |
| 1 | 0 | 1 | someone who knows the answer |
| 1/2 | 0.693 | 2 | guessing which way a coin will land |
| 1/6 | 1.792 | 6 | guessing the roll of a dice |
| 1/4096 | 8.318 | 4,096 | picking any of the tokens at random |

So lower is better, and 1 is perfect. No network can get to 1 on real text, because there's never only one way to carry on. After "It was a", even the author could have chosen many different words.

Real guesses aren't all equally good. After "Mr." the network may be almost sure, and at the start of a sentence it may have little idea. The perplexity is a kind of average over all of them.

For these books:

| | Test loss | Perplexity |
| --- | --- | --- |
| Any token, at random | 8.318 | 4,096 |
| Only knowing how common each token is | 6.585 | 724 |
| This network | 4.049 | 57 |

Only compare perplexities which use the same tokens and the same text. A network which reads letters has far fewer to choose from, so its perplexity is much lower, but that doesn't make it better.

### Bits for each letter

To compare networks with different tokens, measure something which is the same for all of them: the letters. It takes two steps, from the same loss:

1. **Bits for each token.** A bit is one choice between two things which are equally likely, such as a coin landing. That has a loss of 0.693, so divide by it: 4.049 / 0.693 = 5.84 bits.
2. **Bits for each letter.** The books kept back have 1,299,452 letters, in 391,682 tokens. That's 3.32 letters for each token, so it's 5.84 / 3.32 = 1.76 bits for each letter.

Lower is better, as with the loss. [finetune](../finetune/README.md) uses this to compare the network here with GPT-2, whose tokens are different.

## The network

It has the same layers as [names_gpt](../names_gpt/README.md#the-layers), with bigger numbers:

| | Names | Books |
| --- | --- | --- |
| Tokens to choose from | 27 | 4,096 |
| Numbers for each token | 28 | 256 |
| Tokens it can read at once | 16 | 128 |
| Transformer layers | 2 | 4 |
| Heads in each | 2 | 4 |
| Parameters | 21,363 | 5,289,472 |

There's also [dropout](../overfitting/README.md#dropout) before each transformer layer and after the last one, which turns off a tenth of the numbers at random while training. With more parameters than tokens to learn from, the network could otherwise start to memorise the books.

## Training a larger network

A larger network is easier to upset. One bad step can undo a lot of learning. Language models are usually trained with three things which help, and this one uses all of them.

### Start slowly, and finish slowly

The **learning rate** is how far each step moves the parameters. Here it changes during training:

```
 highest |     .--.
         |    /    '.
         |   /       '.
         |  /          '.
         | /             '.
    zero |/                '--.
         +----------------------
          start              end
```

- **Warmup:** at the start, the parameters are random, and [Adam](../optimisers/README.md#the-three-updates) has only seen a few gradients to average. So the first steps are tiny, and they grow over the first twentieth of the training.
- **Decay:** then they get smaller again, down to almost zero, so that the network can settle. The curve is part of a cosine, which is why it's called **cosine decay**.

### Limit the size of the gradients

Sometimes a few unusual pieces of text give very large gradients, and the step goes much too far. **Gradient clipping** sets a limit. If the gradients are too large, all of them are made smaller by the same amount.

Their size is measured for all of them together, as the length of one long arrow. For a network with two parameters, and gradients of 3 and 4:

```
size = sqrt(3 x 3 + 4 x 4) = 5
```

If the limit is 1, both are divided by 5, and become 0.6 and 0.8. The step still goes in the same direction, but not as far. In the code it's one line, after `tensor_backward` and before `nn_adam`:

```c
nn_clip_grad(net, 1);
```

For a program without layers, there's an operation which does the same:

| Operation | What it does |
| --- | --- |
| `tensor_clip_grad` | Makes the gradients smaller, if all of them together are larger than a limit |

### Keep the weights small

[Weight decay](../overfitting/README.md#weight-decay) pulls every weight a little towards zero in each step, so that only the useful ones grow large.

## Writing

To write, the network reads the prompt, picks the next token, adds it to the end, and starts again. The [temperature](../names/README.md#temperature) is 0.8, which is a bit more careful than its real chances. [sampling](../sampling/README.md) compares this with other ways to pick.

It can only read 128 tokens at once, which is about 400 letters. To write more than that, it has to forget the beginning. When it runs out of room, it keeps only the last 64 tokens and carries on from those. So it can't remember how a long story started.

### The prompt sets the style

Nobody told the network that there are plays and novels, or who wrote what. But it has learned that different kinds of text carry on in different ways. This prompt is the name of someone about to speak in a play, on a line of its own. These are the first few lines of what it writes:

```
HAMLET.
What can ever have so much night?

BOYET.
What, say you?

CYMBELINE.
Not a cowardly man, that I am not gone.

THERSITES.
Prithee, do I be patient.

APEMANTUS.
Well, good sir,
You have a dream before that you will do no longer,
And for this day let him be a fellow to it.

SEBASTIAN.
O, what say you? Come, I pray thee, be ready.
I trust thee, come; come live.

[Exeunt.]

SCENE II. The Palace.

Enter the Gentlemen and Juliet.
```

It has the speakers, the stage directions and even the next scene, though the names are from seven different plays. This prompt could come from a novel by Jane Austen:

> "My dear Emma," said Mrs. Weston. "You are a new relation."
>
> "You are sure that I have not now saying possible."
>
> Mr. Knightley had been very good. "I cannot persuade you, my dear, Miss Fairfax, sir."

This is how prompts work in much larger models too. They've read many kinds of text, and the prompt tells them which kind to carry on with.

## What limits it

- **It doesn't make sense.** The grammar is often nearly right, but there's no story. It has learned which words go together, and very little about what they mean.
- **It makes up words.** Rarer words are in several tokens, and it can put pieces together which don't belong.
- **It hasn't read much.** 3.5 million tokens is a lot of books for a person, but GPT-2 learned from thousands of times more, with a network over 20 times larger.
- **The GPU spends a lot of the training waiting.** It does the slowest operations, one at a time, and the CPU does the rest in between: see [metal](../metal/README.md#the-rest-of-the-work).
- **It only carries on from where you start it.** There's no way to reply to what it wrote. But the plays are full of people taking turns to speak, and [turns](../turns/README.md) uses that to have a conversation.

The program which trains it exits with a failure, without saving anything, unless the test loss is at least 1 better than guessing from how common each token is.
