# Names

Makes up new names, one character at a time, after learning from 7,200 real ones.

```bash
make names
```

There are two operations for it:

| Operation | What it does |
| --- | --- |
| `tensor_gather` | Looks up rows of a table, to turn each character into numbers. The layer `nn_embedding` uses it |
| `tensor_sample` | Picks the next character at random, by its chance |

This is a very small **language model**. GPT-2 writes text with the same loop: predict what comes next, pick something, add it to the end, repeat.

```bash
  embed    27 of 16, x 3
  linear   48 -> 128
  tanh
  linear   128 -> 27
  10187 parameters
```

```
Test loss, guessing with no idea:              3.296
Test loss, guessing by how common letters are: 2.821

epoch  1  train loss 2.422  test loss 2.273
epoch  5  train loss 2.102  test loss 2.118
epoch 10  train loss 2.022  test loss 2.073
epoch 15  train loss 1.979  test loss 2.056

Most similar letter to each, by embedding:
  a:e b:v c:f d:s e:a f:z g:w h:j i:j j:h k:r l:v m:b
  n:h o:u p:q q:x r:z s:t t:s u:o v:l w:g x:q y:v z:f

Temperature 0.5:
  jayla jarrel rand jaylen mari charley carrina latany
  43% of 1000 are in the list of real names

Temperature 1.0:
  antuyanna dimiloral zantea chermani emi stell kiyla justiy
  16% of 1000 are in the list of real names

Temperature 1.5:
  codwefdeyhan sco lucie alburronnane fe madworoni san coderetzasezrig
  6% of 1000 are in the list of real names
```

It takes about three seconds.

## Turning names into training set examples

The network sees three characters and predicts the next. "ann" gives four examples, where `.` marks the start or end of a name:

| Sees | Should predict |
| --- | --- |
| `...` | `a` |
| `..a` | `n` |
| `.an` | `n` |
| `ann` | `.` |

So this is classification again, as with the digits, but with 27 classes: 26 letters and the end of the name. The loss is the same cross-entropy.

There's no single right answer, though. After "jo" both "h" and "s" are fine. The loss can't reach zero, and what's wanted from the network is good *probabilities*. That's why it's compared with two simple guesses, and not scored by accuracy.

## Embeddings

A network can only do arithmetic, so characters have to become numbers. First, each gets an index:

| Character | `.` (start or end) | `a` | `b` | `c` | ... | `z` |
| --- | --- | --- | --- | --- | --- | --- |
| Index | 0 | 1 | 2 | 3 | ... | 26 |

The index is only a label. Used directly in a multiplication, it would claim that "c" is three times "a", and that "a" is more like "b" than like "e". Neither is true.

So the index is used to look up a row in a table instead. The table has 27 rows, one for each character, and 16 columns. A character's row is its **embedding**, and that's what the rest of the network sees.

### Why a row, and not one number?

Because letters are alike in several ways at once. With one number each, all the letters would have to sit along a single line. With several, two letters can be close in one way and far apart in another. If you filled in the table by hand, you might choose columns like these:

| | Vowel? | Common? | Often ends a name? |
| --- | --- | --- | --- |
| `a` | 1 | 1 | 1 |
| `e` | 1 | 1 | 1 |
| `n` | 0 | 1 | 1 |
| `j` | 0 | 0.1 | 0 |

But nobody fills it in. The table starts random, and is trained like any other weights: the gradients nudge each row towards whatever helps to predict the next character. So the real columns have no names, and usually no obvious meaning.

This is the same idea as the filters in the [conv](../conv/README.md) example. Nobody designs those either: they start random, and training finds useful ones. Both are also shared between positions. A filter is used all over the image, and the table is used for all three characters, so whatever is learned about "a" in one place applies in the others.

### Why 16?

It's a choice, like the size of the hidden layer. Nothing about the alphabet requires it. Too few numbers and the letters can't be told apart well enough. More keeps helping, but less and less, and makes the next layer bigger. This is the loss on 800 of the training names, kept aside for this:

| Numbers in each row | Loss |
| --- | --- |
| 1 | 2.381 |
| 2 | 2.261 |
| 4 | 2.167 |
| 8 | 2.102 |
| **16** | 2.063 |
| 32 | 2.046 |
| 64 | 2.042 |

Language models do the same with a much bigger table. The smallest GPT-2 has 50,257 rows, one for each word or piece of a word, and 768 columns.

### In the network

```mermaid
flowchart LR
    w["3 characters<br/>(int32)"] --> g["gather<br/>3 rows of 16"] --> f["48 numbers"] --> l1["linear 48→128"] --> t["tanh"] --> l2["linear 128→27"] --> z["27 logits"]
    e["embedding<br/>[27,16]"] --> g
```

The network sees three characters, so it looks up three rows and joins them end to end: 3 × 16 = 48 numbers. `tensor_gather` does the lookup. Going backwards, each row gets the gradients from every place it was used, and rows which weren't used get none.

### What it learned

Letters which behave alike should end up with similar rows. Some clearly do: the closest letter to "a" is "e", and the closest to "o" is "u". Nobody told the network what a vowel is. Others, such as "x" and "q", are too rare in names to learn much about.

### In the real world: word2vec

The same trick works for whole words. [word2vec](https://code.google.com/archive/p/word2vec/), published by Google researchers in [2013](https://arxiv.org/abs/1301.3781), trains a table with one row for each word. Like this example, it does so by predicting: given the words around a gap, which word is missing? Or the other way round, given a word, which words are near it?

The predictions aren't the point. Once it's trained, you keep the table and throw the rest away. Words used in similar ways have ended up with similar rows, so "Paris" is close to "Rome". Google published a table with 300 numbers for each of 3 million words and phrases, learned from about 100 billion words of news.

Even the directions between rows mean something. The best-known example is:

```
king - man + woman ≈ queen
```

Taking "man" away from "king" leaves something like "royal", and adding "woman" to that lands close to "queen". Nobody put that in. It comes from how the words are used.

The table learns whatever is in the text, including its prejudices. The same arithmetic on the news table [linked men with "computer programmer" and women with "homemaker"](https://arxiv.org/abs/1607.06520).

Embeddings are now used wherever things need comparing by meaning:

- **Search**: turn each document into a row of numbers, and the question too, then find the closest documents. They can match without sharing a word.
- **Recommendations**: films or songs liked by the same people get similar rows.
- **Images and text together**: a photo of a dog and the words "a dog" get similar rows, so one can be used to find the other ([#28](https://github.com/djthorpe/c-tensor/issues/28)).
- **Language models**: the first layer of GPT-2 is a table like this one. word2vec gives a word the same row everywhere, so a river "bank" and a money "bank" share one. The later layers of a language model adjust it to suit the sentence.

## Picking the next character

Back to the 27 characters. The network has looked up its three rows and turned them into 27 logits, one for each character that could come next. Now it has to choose one.

Always picking the likeliest character would give the same name every time. `tensor_sample` picks at random instead, using the network's probabilities, as in [softmax](../softmax/README.md).

### Temperature

The **temperature** sets how much of a risk to take. Every logit is divided by it before softmax turns them into probabilities. Softmax only cares about the *gaps* between logits, so:

- dividing by a number below 1 widens the gaps, and the favourites pull further ahead
- dividing by a number above 1 narrows them, and the outsiders get more of a chance

These are the network's real probabilities for what comes after "jo":

| Next | Logit | 0.1 | 0.5 | 1.0 | 1.5 | 100 |
| --- | --- | --- | --- | --- | --- | --- |
| `s` | 2.31 | 95.5% | 36.8% | 18.7% | 12.8% | 3.8% |
| `r` | 1.98 | 3.4% | 18.9% | 13.4% | 10.3% | 3.8% |
| `h` | 1.85 | 1.0% | 14.7% | 11.8% | 9.4% | 3.8% |
| `n` | 1.62 | 0.1% | 9.2% | 9.4% | 8.1% | 3.8% |
| `z` | -0.94 | 0.0% | 0.1% | 0.7% | 1.5% | 3.7% |
| `q` | -3.70 | 0.0% | 0.0% | 0.0% | 0.2% | 3.6% |

- **Near 0**, it nearly always picks the favourite, so the names are all much the same. `tensor_sample` treats 0 itself as "always pick the favourite".
- **0.5** plays it safe. The names are believable, but more of them are copies of real ones.
- **1** uses the probabilities as the network learned them.
- **1.5** takes chances. An unlikely letter leads to a window the network has rarely seen, so its next guess is worse too, and names soon stop looking like names.
- **Very high**, every character is about as likely as any other, at 1 in 27. The network's opinion no longer counts.

The order never changes: `s` is always the likeliest. Nor does the network, as the temperature is only used when picking, and not in training.

The name comes from physics, where the same formula says how likely particles are to be in each energy state. When it's cold they settle into the lowest ones, and when it's hot they spread out.

A name that isn't in the list may still be a real one: the list only has the 8,000 most common.

## What limits it

Three characters isn't much to go on. By the sixth letter, the network has forgotten how the name began. Here's the loss with other window sizes, measured in the same way as the row sizes above:

| Window | Loss |
| --- | --- |
| 1 | 2.406 |
| 2 | 2.180 |
| 3 (used here) | 2.063 |
| 4 | 2.043 |
| 6 | 2.012 |

A longer window helps, but only the table is shared between positions. The first linear layer has separate weights for each one, so a longer window means more weights, and what that layer learns about one position doesn't carry over to the next. A [recurrent network](../names_rnn/README.md) reads one character at a time, using the same weights every time, and keeps a memory of what came before.

## The data

`names.txt` has the 8,000 most common names given to babies in the United States from 1880 to 2014, the most common first. It comes from the Social Security Administration's [national data](https://catalog.data.gov/dataset/baby-names-from-social-security-card-applications-national-data), which data.gov lists as public domain (CC0). Every tenth name is kept back for testing.

The program exits with a failure unless the test loss beats the letter-frequency guess by at least 0.5.
