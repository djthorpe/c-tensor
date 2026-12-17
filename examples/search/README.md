# Search: finding text by what it means

A language model only knows what was in its training, and it makes up the rest. The best help is to give it the facts to read along with the question. First, something has to find them.

This example searches 864 paragraphs from Wikipedia for the one which answers a question. It does it in two ways:

```
Which inventor liked to feed birds?
```

By the words in the question, it finds a paragraph with a lot of birds in it:

```
The region is home to about 2.5 million insect species, tens of thousands of plants, and some 2,000 birds and mammals.
```

By what the question means, it finds the right one, which has neither "inventor" nor "birds" in it:

```
Near the end of his life, Tesla walked to the park every day to feed the pigeons and even brought injured ones into his hotel room to nurse back to health.
```

```bash
make CTENSOR_METAL=ON search
```

The first time, it downloads the paragraphs (35 MB) and trains for about 11 minutes on an M4 Max. It also needs the network from [instruct](../instruct/README.md), and trains that if it isn't there. After that it takes a few seconds. To ask something else:

```bash
make CTENSOR_METAL=ON search PROMPT="How did the plague reach Europe?"
```

## The paragraphs

They're from [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), the Stanford Question Answering Dataset. People were shown a paragraph from Wikipedia, and wrote questions which it answers. Everyone may use it, under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) licence.

That makes it easy to test a search. For each of 4,388 questions, the right paragraph is known. So the test is how often a search puts that one first, out of 864.

Another 8,511 paragraphs are for training. They're about other subjects, so nothing which is searched for here has been seen before.

## Searching by words

The simplest way is to look for paragraphs with the same words as the question. Checking every paragraph each time would be slow, so there's an **index**, like the one at the back of a book: every word in order, with the paragraphs it's in.

Each paragraph then gets a score, by three rules:

- **Rare words count for more.** "Turnovers" is in very few paragraphs, so it says a lot about where to look. "The" is in nearly all of them, and says nothing.
- **More than once is better, but not by much.** A paragraph with "Newton" twice is a better guess than one which has it once. Ten times isn't ten times better.
- **Long paragraphs count for less.** They have more words of every kind, so a match is more likely to be chance.

This way of scoring is called **BM25**. It's from the 1990s, needs no training, and search engines still use it. It puts the right paragraph first for 80% of the questions.

It can't see that two words mean the same. To this search, "birds" and "pigeons" are as different as "birds" and "Tuesday".

## Searching by meaning

In [names](../names/README.md#embeddings), each letter has a row of numbers, and letters which are used in the same way have similar rows. That's called an **embedding**. The same works for a whole text: turn each paragraph into one row of numbers, so that texts with a similar meaning have similar rows. Then do the same with the question, and look for the closest.

It might look like this, if there were only three numbers in a row, and somebody had chosen what they mean:

| | About animals? | About people? | About sport? |
| --- | --- | --- | --- |
| Which inventor liked to feed birds? | 0.8 | 0.9 | 0 |
| Tesla walked to the park to feed the pigeons | 0.9 | 0.8 | 0.1 |
| The region is home to 2,000 birds and mammals | 1 | 0 | 0 |
| Newton was sacked seven times | 0 | 0.8 | 1 |

The first two rows are alike, though they share only small words and "feed". Here there are 768 numbers in each, and nobody has chosen what they mean.

### How alike are two rows?

Multiply each number in one row by the number in the same place in the other, and add up the results. Where both are large, or both are far below zero, the total goes up. Where they disagree, it goes down.

A row with larger numbers would win every time, so they're all brought to the same size first. Then the result is 1 for rows which point the same way, 0 for rows which have nothing to do with each other, and -1 for opposites. This is nearly the same as **cosine similarity**, the name it has in most other programs.

### Where do the rows come from?

GPT-2 already makes a row of 768 numbers for each token, in its last layer but one. Normally, these are turned into the chances for the next token. Leave that step out, and take the average of the rows for all the tokens. That's one row for the whole text.

It doesn't work:

| | Right paragraph first | In the best five |
| --- | --- | --- |
| By words | 80% | 92% |
| By meaning, with GPT-2 as it is | 4% | 9% |

GPT-2 was trained to guess the next token. Its rows are good for that, but nothing ever told it that a question and its answer should have similar ones.

## Training it to match

So that's what it's trained to do. Each step takes 32 questions with their paragraphs, and turns all of them into rows. Then each question has to pick its own paragraph out of the 32.

This is how alike they might be, with only three:

| | Tesla's pigeons | The Super Bowl | The plague |
| --- | --- | --- | --- |
| Which inventor liked to feed birds? | **0.7** | 0.1 | 0.2 |
| How many turnovers did Newton have? | 0.1 | **0.8** | 0 |
| How did the plague reach Europe? | 0.2 | 0.1 | **0.9** |

The right answers are on the diagonal. Picking one out of 32 is the same task as picking one digit out of 10 in [mnist](../mnist/README.md), so it has the same loss: softmax, then cross-entropy. To make it smaller, the rows for a question and its paragraph have to move together, and those for the others apart. This is called **contrastive learning**.

Nobody has to find wrong answers to train with. Every paragraph is the right one for its own question, and a wrong one for the other 31.

In the code, it's a few lines:

```c
tensor_t *alike = meaning_compare(pool, questions, paragraphs);      // [32, 32]
tensor_t *sharper = tensor_mul(pool, alike, tensor_scalar(pool, 20)); // See below
tensor_t *loss = tensor_cross_entropy(pool, sharper, labels);        // 0, 1, 2, ... 31
```

Numbers from -1 to 1 are too close together for softmax: even a perfect match would only get a small part of the chance. Multiplying by 20 spreads them out. It's the same as a [temperature](../sampling/README.md#temperature-a-recap) of 0.05.

Only the few extra numbers of [LoRA](../finetune/README.md#lora-training-only-a-few-numbers) are trained. That turned out to be better than training all the weights, as well as faster. These are the results after 300 steps, and after the 1,000 which are used here:

| | Right paragraph first | In the best five | Time |
| --- | --- | --- | --- |
| GPT-2 as it is | 4% | 9% | |
| All the weights, 300 steps | 32% | 59% | 6 minutes |
| LoRA, 300 steps | 38% | 66% | 4 minutes |
| **LoRA, 1,000 steps** | 52% | 79% | 11 minutes |

## Which is better?

By words, easily: 80% against 52%. But this test suits it. The people who wrote the questions were looking at the paragraph, so they used its words. When you search for something, you don't know which words the answer has.

So here are the same questions, split by how many of their rarer words are in the right paragraph:

| Words shared | Questions | By words | By meaning | Both |
| --- | --- | --- | --- | --- |
| None | 105 | 0% | 15% | 0% |
| Up to a third | 786 | 42% | 38% | **53%** |
| Up to two thirds | 2,382 | 88% | 55% | 89% |
| More | 1,140 | 98% | 60% | 97% |
| **All of them** | 4,413 | 80% | 52% | **83%** |

Searching by words depends on having them. Searching by meaning changes much less.

They also make different mistakes, which is why using both is best. The two kinds of score have different sizes, so first each is turned into how far it is above the average paragraph. Then they're added up. This is called **hybrid search**, and many search engines for chatbots do something like it.

It isn't always better. If the right paragraph has none of the words, the score for words only favours others which do, and it drowns out the other one. That's what happens to the question about birds: both together pick the wrong paragraph, with 2,000 birds in it.

## Giving it what was found

Now the paragraph goes in front of the question, and the network from [instruct](../instruct/README.md) answers. It wasn't trained to read anything first, and isn't trained any more here.

```
How many turnovers did Cam Newton have?
```

From memory:

```
Cam Newton had a total of 6 turnovers.
```

After reading the paragraph which was found:

```
Newton had three turnovers in Super Bowl 50.
```

Three is right. Finding some text and putting it in front of the question is called **retrieval-augmented generation**, or RAG. It's how chatbots answer questions about your own documents, or about today's news.

The search and the answer can each go wrong, so it's worth testing them apart. This is with 402 of the questions:

| What it read | Right answers |
| --- | --- |
| Nothing | 3% |
| What was found by words | 29% |
| What was found by both | 30% |
| The right paragraph, every time | 33% |

- **Reading helps enormously.** It gets ten times as many right, without any more training.
- **The search isn't what holds it back.** Even a perfect search would only add a little. Given the right paragraph, the network still gets two in three wrong.

Larger networks are much better at reading. There, finding the right text is usually the hard part.

### A wrong paragraph is worse than none

Here's the question about birds again, with the paragraph about the rainforest to read:

```
The inventor of the bird feeder was a man named Carlos de Oliveira.
```

There's nobody of that name in the paragraph. It made one up, and sounds sure of it. So a chatbot which has searched can still be wrong, and it's worth looking at the text it found.

## In the code

- `squad.c` reads the paragraphs and questions.
- `search.c` has both ways to search, and adds them up.
- `train.c` trains GPT-2 to match questions with paragraphs.
- `main.c` searches, and asks the network.

The paragraphs only have to be turned into rows once. After that, a question is compared with all 864 of them, one by one, which takes no time worth measuring. With many millions, programs called **vector databases** avoid looking at every row, and may miss the best one now and then.

To measure everything in the tables above:

```bash
make CTENSOR_METAL=ON search_test
```

## What limits it

- **It's a small test.** There are only 864 paragraphs, on 48 subjects. With millions, far more of them would look right.
- **One row has to stand for a whole paragraph.** A name or a number which is mentioned once hardly changes it. That's where searching by words is better.
- **It always finds something.** If none of the paragraphs has the answer, it still returns the closest one.
- **It always searches, and only once.** It can't decide that a question needs no search, or try again in other words. For that, the network has to ask for a search itself, which is called [tool calling](https://github.com/djthorpe/c-tensor/issues/58). But a program has to read what it asks for, so it has to be written in exactly the right form, and nothing here makes the network do that. The next step is a [grammar](https://github.com/djthorpe/c-tensor/issues/57), which does: at each step, only the tokens which fit the form can be picked.
