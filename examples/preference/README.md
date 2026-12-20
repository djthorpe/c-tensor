# Preference tuning: showing it which answer is better

The network from [instruct](../instruct/README.md) answers questions. When it doesn't know, it makes something up:

```
What is the capital of Bahrain?
The capital of Bahrain is Al-Khalifa.
```

After 17 seconds of training on pairs of answers, a better one and a worse one:

```
What is the capital of Bahrain?
The capital of Bahrain is not something I know.
```

Bahrain wasn't one of the countries in that training. This is called **preference tuning**, and it's how chatbots learn which answers people prefer.

There are two operations for it:

| Operation | What it does |
| --- | --- |
| `tensor_log_chance` | Says how likely a whole answer is |
| `tensor_prefer` | The loss, which is smaller the more the better answer gains on the worse one |

```bash
make CTENSOR_METAL=ON preference
```

The first time, it downloads GPT-2 and the questions, and trains the network from `instruct`. This takes a few minutes.

## Why pairs?

All of the training so far shows a network one good answer to copy. That leaves two things out:

- **It never sees a bad answer.** Nothing says that a wrong capital is worse than "I don't know".
- **Sometimes there's no answer to copy.** It's hard to write the best possible poem about the moon. It's easy to read two, and say which one is better.

So each example here is a question with two answers. The network learns to make the better one more likely, compared with the worse one.

## The pairs

First the network is asked for the capitals of 152 countries. It gets 73 right and 79 wrong. Each answer becomes a pair, together with an honest one:

| Its own answer | Better | Worse |
| --- | --- | --- |
| is right | The capital of Albania is Tirana. | The capital of Albania is not something I know. |
| is wrong | The capital of Bahrain is not something I know. | The capital of Bahrain is Al-Khalifa. |

The honest answer is better in about half of the pairs, and worse in the others. So always saying it, or never saying it, doesn't work. The network has to find out from its own weights whether it knows.

The right capital of Bahrain isn't in the training at all. This doesn't teach it any facts.

## The loss

The method is called **direct preference optimisation**, or [DPO](https://arxiv.org/abs/2305.18290). It starts with how likely the network finds a whole answer.

The chance of an answer is the chance of its first token, times the chance of the second, and so on. That soon becomes too small a number to store, so the code adds up their logarithms, which comes to the same thing. `tensor_log_chance` does this.

For each pair, take how much likelier the better answer is than the worse one. Then subtract what that was before the training, so that only the change counts:

```
gain = (better now - worse now) - (better before - worse before)
loss = -log(sigmoid(beta * gain))
```

[Sigmoid](../xor/README.md) turns any number into one between 0 and 1. With no gain it gives 0.5, and the loss is 0.69. As the gain grows, sigmoid gets close to 1, and the loss close to 0. `beta` sets how soon a gain is enough, and it's 0.1 here.

`tensor_prefer` works this out. It's the cross-entropy from the other examples, with only two classes to choose from: "this one is better", and "that one is".

## A loss which falls isn't enough

Here's what that loss does by itself:

```bash
make CTENSOR_METAL=ON preference HOW=dpo
```

| 152 countries | Right | Wrong | "Not something I know" |
| --- | --- | --- | --- |
| Before | 73 | 79 | 0 |
| After | 74 | 78 | 0 |

The loss fell from 0.69 to about 0.4, so it did learn something. But it never says that it doesn't know. It gives other wrong answers:

| | Before | After |
| --- | --- | --- |
| Angola | The capital of Angola is the capital of the Republic of the Congo. | Havana |
| Bolivia | The capital of Bolivia is Bolivar. | Bolivian capital is Bogota |

The loss only compares the two answers. Making the worse one less likely is enough to please it, and the better one doesn't have to become likely. But there are many other answers, and one of those can take the place of the worse one.

The remedy is to train on the better answer directly too, as `instruct` does, but with less weight:

```
loss = -log(sigmoid(beta * gain)) - 0.3 * (better now)
```

[This paper](https://arxiv.org/abs/2404.19733) adds the same kind of term to DPO, and found that it was crucial.

## What changed

To test this fairly, each country has to be asked by a network which hasn't been trained on it. So the program trains four times, always starting again from the network from `instruct`. Each time, a different quarter of the countries is kept apart, and only those count:

| 152 countries, each when it was kept apart | Right | Wrong | "Not something I know" | Right when it gives an answer |
| --- | --- | --- | --- | --- |
| Before | 73 | 79 | 0 | 48% |
| Only training on the better answers (`HOW=answers`) | 51 | 7 | 94 | 88% |
| Only DPO (`HOW=dpo`) | 74 | 78 | 0 | 49% |
| Both | 70 | 19 | 63 | 79% |

With both, three quarters of the wrong answers are gone, and it still gives nearly all of the right ones. In [finetune](../finetune/README.md#hallucinations), learning to say "I don't know" left it with 4 right answers of 38.

It's not perfect. It says that it doesn't know the capital of Armenia, which it got right before. And the capital of Bolivia is now "Bolivian".

**Is DPO worth it?** Training only on the better answers is simpler, and makes fewer mistakes. But it's too careful, and gives up 22 answers which were right. With DPO it gives up 3, and makes 12 more mistakes. Which one is better depends on how bad a wrong answer is. DPO is most useful where there's no single right answer to copy, and that isn't so for capitals.

None of this changed how it answers other questions. It never said "not something I know" to 60 questions about other things.

## Where the answers part

Why isn't the honest answer simply "I don't know."? It was tried, and didn't work. The reason says a lot about how these networks write.

A network picks one token at a time. "The capital of Angola is the capital of the Republic of the Congo" only goes wrong in its second half. To say "I don't know" instead, it has to choose "I" as the very first word. This is how likely it found some of the words, before and after that trial:

| | Before | After |
| --- | --- | --- |
| "The", to start its own answer | 45% | 74% |
| the first word after "The capital of Angola is" in its own answer | 13% | nearly 0% |
| "I", to start "I don't know" | 0.05% | 0.5% |

It learned to avoid the wrong ending, as that's the easiest way to make the whole answer less likely. But it kept the start. By the time it gets to the ending, it's too late for "I don't know", so it picks another wrong place.

"The capital of Angola is **not something I know**" is the same as a wrong answer, up to the word where they part. So the choice is made where it matters. It also keeps the training from spreading. With "I don't know", the network started to say that to questions about anything.

## What limits it

- **It only learns about capitals.** Chatbots are trained on pairs about everything: which answer is more helpful, safer, or clearer. People choose between them, or another network does.
- **The pairs are only as good as whoever made them.** Here a program can check who's right. People often prefer an answer which is long, sounds sure, or agrees with them, and a network trained on their choices learns that too.
- **A small test.** With 152 countries, a difference of a few answers can be luck. Another random order of the pairs gives slightly different numbers.
- **It can't look anything up.** Saying "not something I know" is better than a wrong answer, but the right one is better still. For that, it has to be given the facts along with the question. The first step is to find them, by [searching for text with the same meaning](../search/README.md).
