# Sampling: choosing the next word

A language model doesn't write text. It gives every token a chance of coming next, and something else has to pick one. This example uses the same network with the same prompt, and only changes how the token is picked.

Always taking the likeliest:

```
The best thing about the sea is that it's so far away. It's so far away that you can't see it. It's so far away that you can't see the sun. It's so far away that you can't see the moon. It's so far away that you can't see the stars. It's so far away that you can't see the stars
```

Only picking from the likeliest 40:

```
The best thing about the sea is the ocean!" said Stalley to her. "The whole island was flooded from the side for several days, while I was lying down! The rain had stopped and I realized that the ocean must have been really hot, and thus I left it."
```

There's one operation for it, and `nn_generate` uses it for every token which it writes:

| Operation | What it does |
| --- | --- |
| `tensor_pick` | Picks the next token, after leaving some of them out or making them less likely |

```bash
make CTENSOR_METAL=ON sampling
```

It uses [GPT-2](../gpt2/README.md), and nothing is trained. The writing takes a few seconds, and the measurements about six minutes on an M4 Max. To skip those, and only see how it carries on from a text of your own:

```bash
make CTENSOR_METAL=ON sampling PROMPT="It was a dark night, and"
```

## Why not take the likeliest?

It sounds like the best choice. Taking the likeliest token each time is called **greedy** picking, and it has two problems:

- **It goes round in circles.** Once "It's so far away" is there twice, it's the likeliest thing to come next, so it's picked a third time. That makes it likelier still.
- **It's always the same.** The same prompt gives the same text, every time.

## Why not pick any of them?

[names](../names/README.md) picks at random, using the chances the network gives. A token with a chance of 5% is picked one time in 20. With 27 letters, that works well.

GPT-2 has 50,257 tokens. Nearly all of them make no sense at any one place, and each has a tiny chance. But there are so many that together they matter:

| After | Likeliest | The best 40 together | All the others together |
| --- | --- | --- | --- |
| A, B, C, D, E, | F, 94% | 99% | 1% |
| For breakfast I had | a, 27% | 71% | 29% |

So after "For breakfast I had", more than one pick in four is something unlikely. The network then has to carry on from that, and the text soon wanders off:

```
The best thing about the sea is that not even the Germans created a vacuum, when we are talking about dialects. But we determine both the territory of the sea and the direction of the seas themselves.
```

## Temperature: a recap

**Temperature is a number which every score is divided by**, before softmax turns the scores into chances. It doesn't keep or remove any tokens. It changes how far apart their chances are:

| | Temperature 0.5 | Temperature 1 | Temperature 2 |
| --- | --- | --- | --- |
| a | 69% | 50% | 36% |
| the | 25% | 30% | 28% |
| my | 6% | 15% | 20% |
| some | 0.4% | 4% | 10% |
| purple | 0.03% | 1% | 5% |

- **At 1**, the chances are the network's own.
- **Below 1**, the likely ones get likelier, so the text is more careful.
- **Above 1**, they're closer together, so the text is more adventurous.
- **At 0**, it always takes the likeliest. Nothing can be divided by zero, so that's treated as a special case.

The order never changes: "a" is the likeliest at any temperature. [names](../names/README.md#temperature) shows what it does to the names it makes up.

A low temperature makes "purple" rare, but never rules it out. With thousands of tokens like that one, rare isn't always enough.

## Leaving out the unlikely ones

There are two common ways to do this. Both start from the likeliest token and work down, and they differ in when they stop:

- **Top-k is a count.** Keep the `k` likeliest tokens, however likely they are.
- **Top-p is a probability.** Keep the fewest tokens whose chances add up to at least `p`.

With the same words, at temperature 1:

| | Chance | Added up | `top_k` 2 | `top_p` 0.9 |
| --- | --- | --- | --- | --- |
| a | 50% | 50% | keep | keep |
| the | 30% | 80% | keep | keep |
| my | 15% | 95% | | keep |
| some | 4% | 99% | | |
| purple | 1% | 100% | | |

Top-p needs "my" as well, as the first two only come to 80%. Then one of the words which were kept is picked at random. Their chances are scaled up to make 100% again, so with `top_k` at 2, "a" goes from 50% to 62.5%.

### Top-k: a count

OpenAI used a `top_k` of 40 for the examples they published with GPT-2. The other 50,217 tokens can't be picked at all. It comes from [a paper](https://arxiv.org/abs/1805.04833) about writing stories.

The count is the same everywhere, but how many tokens make sense depends on the place. After "A, B, C, D, E," there's only one, and after "For breakfast I had" there are hundreds. Forty is too many for the first, and too few for the second.

### Top-p: a probability

With a probability, the count changes to suit the place. With `top_p` at 0.9:

| After | Likeliest | Tokens kept |
| --- | --- | --- |
| A, B, C, D, E, | F, 94% | 1 |
| The Golden Gate Bridge is in San | Francisco, 89% | 2 |
| Monday, Tuesday, Wednesday, | Thursday, 79% | 3 |
| She opened the door and | saw, 11% | 436 |
| For breakfast I had | a, 27% | 564 |

Where the network is sure, there's almost no choice. Where it isn't, there's plenty. It's also called **nucleus sampling**, and it comes from [a paper](https://arxiv.org/abs/1904.09751) about why text from networks goes wrong.

## Not repeating

Another way out of the circles is to make a token less likely once it has been used. With `repeat` at 3, the chance of each of the last 64 tokens is divided by 3, and then the likeliest is taken:

```
The best thing about the sea is that it's so far away. It's not like you're going to see a lot of people on the other side of the ocean, but there are some places where you can see a lot of people."
```

It helps, but it's a blunt tool. Good writing repeats some words all the time, such as "the", and the name of whoever it's about. This makes those less likely too.

## Which is best?

It's hard to say by reading a few examples, so here are some numbers. GPT-2 reads the first 48 tokens of 24 passages from Wikipedia, and writes the next 150. People wrote those passages, so there's something to compare with:

- **Repeats:** how many runs of 4 tokens were already there before.
- **Surprise:** how unlikely GPT-2 finds each token, in bits. If every token were a choice between 2 that are equally likely, that would be 1 bit, and between 16, 4 bits.
- **Capitals:** how many of 152 countries it gets right, finishing "The capital of Japan is the city of".

| | Repeats | Surprise | Capitals |
| --- | --- | --- | --- |
| The likeliest | 80% | 0.58 | 57 |
| The likeliest, `repeat` 3 | 44% | 1.29 | 58 |
| `temperature` 0.8 | 8% | 3.38 | 23 |
| `top_k` 40 | 6% | 3.40 | 21 |
| `top_p` 0.9 | 2% | 4.41 | 16 |
| `temperature` 0.8 and `top_p` 0.9 | 16% | 2.52 | 18 |
| Any of them, by its chance | 1% | 5.79 | 15 |
| **What people wrote** | 1% | 4.66 | |

Except for the first two rows, some of this is luck. With other random picks, `temperature` 0.8 had 5% repeats and 20 capitals. So small differences don't mean much, but the large ones are there each time.

### People don't write the likeliest word

The passages which people wrote are far more surprising than the likeliest text, at 4.66 bits against 0.58. There's a reason for that. If you can guess the next word, there's little point in saying it.

Picking any token is too surprising, at 5.79. Of these ways, `top_p` comes closest to people.

Using two settings together is more careful than either alone. With a `temperature` of 0.8 as well as `top_p`, it starts to go round in circles again.

That doesn't make it true, or even sensible. It only means that the words are about as hard to guess.

### Facts are different

The capital of Japan isn't a matter of style. There's one right answer, and here the likeliest is right more than twice as often as any way of picking at random.

Even when the network knows, it gives the right answer only a part of the chance. "Tokyo" gets 12%, and the rest goes to other places, and to other ways of carrying on. Picking at random means often picking one of those.

So some of what's called a [hallucination](../finetune/README.md#hallucinations) isn't the network's mistake. It had the right answer as its best guess, and something else was picked.

| For | Use |
| --- | --- |
| Facts, sums, and anything with one right answer | the likeliest, or a low temperature |
| Stories, ideas, conversation | `top_p` at about 0.9, or a temperature a little below 1 |

Programs for using language models have the same settings, often with the same names.

## In the code

`nn_generate` takes a `tensor_pick_t`, which says how to pick:

```c
tensor_pick_t pick = {.temperature = 1, .top_p = 0.9f};
n = nn_generate(pool, net, memory, tokens, n, max, end, &pick);
```

Anything which isn't set does nothing. Without a temperature, or with `NULL`, it's always the likeliest. They're used in this order, as each one changes what the next one sees:

1. `allowed`: a function which can rule out any token
2. `repeat`: divide the chance of the last 64 tokens
3. `temperature`: divide the scores, which moves the chances further apart or closer together
4. `top_k`: a count, of the likeliest tokens to keep
5. `top_p`: a probability. Keep the fewest tokens which add up to this much of what's left

Then one is picked at random from those which remain. None of this needs the network. It works on one row of scores, after the network has finished, in `tensor_pick`.

Finding the largest few of 50,257 scores doesn't need them all sorted. They're arranged in a **heap**, where the largest is always at the top. Taking it away brings up the next largest, in about 16 steps. After "A, B, C, D, E," that's done once.

## What limits it

- **Picking can't add anything.** If the network doesn't know the capital of a country, no way of picking will find it. The likeliest is wrong for 95 of the 152.
- **It can't take anything back.** Each token is picked without knowing where it leads. One bad pick stays there, and the rest of the text has to follow from it.
- **The best settings depend on the network.** Larger ones give more of the chance to tokens which make sense, so they need less help.
- **It can't teach the network anything.** It only chooses from what the network finds likely. To make it write in another style, or say "I don't know", it has to be trained some more, as in [finetune](../finetune/README.md).
- **It can't look anything up.** The facts have to come from somewhere else, and be put in front of the question. The first step is to find them, by [searching for text with the same meaning](../search/README.md).
