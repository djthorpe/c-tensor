# GPT-2: using weights someone else trained

[books_gpt](../books_gpt/README.md) learned to write from nine books, in about 10 minutes. This example runs GPT-2, which learned from millions of web pages, on far more computers than you'd have at home. OpenAI published the result in 2019, so anyone can skip the training and just use it.

```bash
make CTENSOR_METAL=ON gpt2
```

The first time, it downloads the network, which is 330 MB. To choose how the text starts:

```bash
make CTENSOR_METAL=ON gpt2 PROMPT="Once upon a time"
```

It also works without a GPU, by leaving out `CTENSOR_METAL=ON`. For writing, it's nearly as fast.

## The same network, only larger

There are several sizes of GPT-2, and this is the smallest. It has the same layers as `books_gpt`, with bigger numbers:

| | books_gpt | GPT-2 small |
| --- | --- | --- |
| Tokens to choose from | 4,096 | 50,257 |
| Numbers for each token | 256 | 768 |
| Tokens it can read at once | 128 | 1,024 |
| Transformer layers | 4 | 12 |
| Heads in each | 4 | 12 |
| Parameters | 5,289,472 | 124,439,808 |
| Learned from | 9 books | 8 million web pages |

In the code, building it looks much the same too:

```c
nn_tokens(net, 50257, 768, 1024);
for (int i = 0; i < 12; i++)
{
    nn_transformer_with(net, 768, 12, NN_ATTENTION_BIAS | NN_THINK_GELU);
}
nn_layernorm(net, 768);
nn_scores(net);
```

There are three small differences, and the weights only work if we copy them exactly.

### GELU

Between its two linear layers, each block needs an activation. Ours used relu, which turns every negative number into zero. GPT-2 uses **GELU**, which is nearly the same, but has a smooth curve where relu has a corner:

| x | -3 | -2 | -1 | -0.5 | 0 | 0.5 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| relu | 0 | 0 | 0 | 0 | 0 | 0.5 | 1 | 2 | 3 |
| GELU | -0.004 | -0.045 | -0.159 | -0.154 | 0 | 0.346 | 0.841 | 1.955 | 2.996 |

With relu, a negative number also has a gradient of zero, so nothing is learned from it. With GELU, slightly negative numbers still count a little.

### Biases

A bias is a number added after multiplying by the weights. In our attention there weren't any, and GPT-2 has them for the query, key, value and mix. They make little difference, and many newer networks leave them out again.

### One table, used twice

The first layer looks up each token in a table, which has a row of 768 numbers for each one. The last layer has to do the opposite: turn 768 numbers into a score for every token.

`books_gpt` learned a second matrix for that. GPT-2 uses the same table again. It compares the 768 numbers with each token's row, by multiplying them together and adding up. The more alike they are, the higher the score. So the network's job is to produce something which looks like the row of the next token.

This is called **weight tying**. The table is 50,257 x 768, which is nearly a third of the whole network, so a second one would take another 154 MB.

## What it learned from

Nobody can read 8 million pages to pick the good ones. OpenAI's [paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) describes how they did it instead:

1. **Choose:** take the links which people posted on Reddit, up to the end of 2017, if they got at least 3 votes more than they lost. Somebody had already decided that those pages were worth reading.
2. **Extract:** keep the article from each page, without the menus and adverts.
3. **Clean:** remove pages which are there more than once. Remove Wikipedia too, as many tests for language models are made from it, and a network shouldn't be tested on what it has read.

That left 40 GB of text, which is about 3,000 times as much as our nine books. They called it WebText.

It was never published, but there's a list of the [1,000 sites](https://github.com/openai/gpt-2/blob/master/domains.txt) with the most pages in it. Other people followed the same steps to make [OpenWebText](https://skylion007.github.io/OpenWebTextCorpus/), which anyone can download.

What's chosen decides what the network knows. GPT-2 writes like the news, blogs and forums of 2017, because that's what people shared.

## How long would it take to train it yourself?

OpenWebText is about 9 billion tokens, so the question is how quickly we can read them. Training a network of this size with this library, an M4 Max gets through about 3,000 tokens a second. That was measured over a few steps, and the rest is worked out from it:

| Training on | Tokens | On an M4 Max |
| --- | --- | --- |
| What fits in one night (8 hours) | 85 million | 8 hours |
| What fits in one day | 256 million | 1 day |
| All of OpenWebText, once | 9 billion | 5 weeks |
| As much as [nanoGPT](https://github.com/karpathy/nanoGPT) used to match GPT-2 | 295 billion | 3 years |

That's running day and night, without stopping. One day would cover less than 3% of OpenWebText.

How much is enough? nanoGPT went through OpenWebText about 33 times, with 8 large GPUs, in about 4 days. A later project, [llm.c](https://github.com/karpathy/llm.c/discussions/481), got a similar result from 10 billion tokens of better-chosen text. It took 90 minutes on 8 GPUs, and cost about $20. At our speed, that would be nearly 6 weeks.

There are two reasons for the difference. Those GPUs are made for this work, and there are 8 of them. And their code gets far more out of each one: a single GPU reads about 60 times as many tokens a second as we do here.

This is why published weights matter. The expensive part has been done once, and everyone can start from there.

## Reading the file

The weights come as a [GGUF](../digits/README.md) file, made for llama.cpp by [mradermacher](https://huggingface.co/mradermacher/gpt2-GGUF) from the [original](https://huggingface.co/openai-community/gpt2). Having the numbers isn't enough. We also have to know what each is for, so [gpt2.c](gpt2.c) does three things:

- **Names:** what the file calls `blk.0.ffn_up.weight` is `think1.weight` in our first block.
- **Rows and columns:** a matrix from 768 numbers to 3,072 can be stored with either as the rows. Theirs are the other way round from ours, so they're transposed.
- **Splitting:** the query, key and value are stored as one matrix, as all three can be calculated at once. We keep them apart.

The file uses [16 bits for each weight](../quantisation/README.md), and we turn them back into 32. That makes 498 MB. The other 77 MB is the tokenizer, and room to [remember what it has read](../faster_writing/README.md).

Training would need as much again for the gradients, and twice as much again for Adam. We're only using the network, so `tensor_pool_use_grad` turns the gradients off before it's built.

## Its tokens

The file has GPT-2's tokenizer as well. It was made the same way as [ours](../tokens/README.md), with more tokens, from web pages instead of books:

```
  It| was| the| best| of| times|,| it| was| the| worst| of| times
  51 letters, 13 tokens: 1026 373 262 1266 286 1661 11 340 373 262 5290 286 1661

  My| smartphone| needs| charging|.
  29 letters, 5 tokens: 3666 11745 2476 11642 13
```

Our tokenizer needed four tokens for "smartphone", and two for "charging". GPT-2 has seen both often enough for each to have its own.

## What comes next?

These are the likeliest tokens to come next, and the chance it gives to each:

```
  "The capital of France is"
    " the" 8%  " now" 5%  " a" 5%  " Paris" 3%  " France" 3%

  "She opened the door and"
    " saw" 11%  " walked" 5%  " found" 4%  " looked" 4%  " stepped" 2%

  "2, 4, 6, 8,"
    " 9" 41%  " 10" 19%  " 11" 9%  " 12" 8%  " 8" 6%

  "for (int i = 0; i <"
    " n" 4%  " num" 4%  " 10" 4%  " 100" 3%  " 2" 3%
```

There are two more, about Australia, in [the section on hallucinations](#hallucinations).

Nobody taught it any geography, grammar or programming. Guessing the next word on enough web pages needs a little of each.

It isn't sure of any of them, though. It knows that Paris has something to do with it, but a sentence which starts that way can go on in many others, such as "the capital of France is now ...". And it doesn't see that the numbers are going up in twos.

## What it writes

```
The old lighthouse keeper was brought home and his wife brought him his sister. He has been found to have died and she is in the care of a relative of the lighthouse keeper. The death of the lighthouse keeper has led to the party's disappearance and the police believe they have been involved in the death of the lighthouse keeper.
```

The grammar is good, and it remembers who the story is about. But the story makes no sense. Other starts give other styles:

```
How to make bread:

1. If you do not have a loaf, you can use any solid, plain flour, such as flour or a thickened wheat bran.
```

It knows what a recipe looks like, but not how to make bread.

It also isn't a chatbot. Ask it a question, and it carries on as a web page might:

```
What is 2 + 2?

Aside from the obvious logical conclusion that your decision is no longer important, there are two primary possible reasons for it.
```

It was only trained to continue text. Chatbots start with a network like this, and are then trained again on many examples of questions and good answers.

Two things to keep in mind if you use it:

- It learned from the web, and that includes the web's prejudices and rudeness.
- OpenAI asks you to make it clear when text was written by GPT-2.

## Hallucinations

Ask GPT-2 to finish a sentence about the telephone:

```
The inventor of the telephone was J. Craig Howard, who founded the telephone company in 1877. He was also an Associate Professor of Computer Science at the University of Pennsylvania, graduating in 1920.
```

None of it is true. Alexander Graham Bell is usually given the credit, and in 1920 no university taught computer science. But it has a name, a job and two dates, and it sounds sure of itself.

This is called a **hallucination**: something a language model writes which sounds right, but isn't true. It's not seeing things, and it's not lying either, as it doesn't know that it's wrong.

### Why does it happen?

**It was trained to write what's likely, not what's true.** Usually those are the same, as most people write "Paris" after "the capital of France is". When they aren't, likely wins:

```
  "The capital of Australia is the city of"
    " Sydney" 22%  " Melbourne" 8%  " Brisbane" 6%  " Perth" 5%  " Canberra" 4%
```

The answer is Canberra. But Sydney is written about far more, so it's the better guess for the next word. This isn't bad luck when picking a token: always taking the likeliest would give Sydney every time.

**It always has an answer.** The last layer gives every token a score, and one is picked. There's no score for "I don't know". We made up a town called Quillfeather, and it carried on as if there was one:

```
The population of the town of Quillfeather is small and prosperous, with many merchants and soldiers of the army. In the year 1376, Guenin was the first to send out a banquet of wine to the city.
```

**One mistake leads to more.** Each token it writes becomes part of what it reads next. Once it has written "J. Craig Howard", the likeliest text to follow is more about him.

**Some facts have no pattern.** Spelling follows rules, and the same words come up again and again, so it learns to spell. Nothing about a person tells you their birthday, so it can only be remembered. If it was hardly ever in the text, the network can't know it, but it does know what a birthday looks like.

That's why the details are the least reliable part: names, dates, numbers, quotes and sources. In the text about scientists which it writes when you run this example, it names a real journal for a study which doesn't exist.

### Do larger models do this?

Yes, though less often. They remember more facts, and they can be trained to say when they aren't sure. But there's a catch, which OpenAI [wrote about](https://openai.com/index/why-language-models-hallucinate/) in 2025. Most tests only count the right answers. As in a multiple-choice exam, a guess might score a point and "I don't know" never does, so models are rewarded for guessing.

They compared two of their models on questions about facts:

| | gpt-5-thinking-mini | o4-mini |
| --- | --- | --- |
| Right | 22% | 24% |
| Wrong | 26% | 75% |
| Didn't answer | 52% | 1% |

Counting only the right answers, the second one looks slightly better. But it's wrong nearly three times as often.

### Training it to say "I don't know"

You can't just add "I don't know" to some answers. If the network does know them, it learns to refuse for no reason. If you teach it the right answers instead, it learns those few facts, and still guesses at all the others. So first, you have to find out what it doesn't know.

This is how Meta did it for [Llama 3](https://arxiv.org/abs/2407.21783) (section 4.3.6):

1. Take a piece of text which the network was trained on.
2. Have a model write a question which the text answers.
3. Ask the network that question several times, without showing it the text.
4. Compare its answers with the text. Another model can do this, as there are far too many to read.
5. If it keeps giving answers which are wrong, write a new example where the answer is to refuse.

The new examples might look like this:

| Question | What it answered | Example to train on |
| --- | --- | --- |
| What is the capital of France? | Paris, Paris, Paris | "Paris." |
| What is the capital of Australia? | Sydney, Melbourne, Sydney | "I'm not sure what the capital of Australia is." |

Then train it some more on thousands of these, in the same way as before: guess the next token, and adjust the weights. This is called **fine-tuning**. The network isn't learning about Australia. It's learning what to say when its answers don't agree with each other.

### Scoring its answers

Another way is to let it answer, give the answer a score, and adjust the weights to make answers with high scores more likely. This is called **reinforcement learning**. What it learns depends on how you score.

GPT-2 gives Sydney a chance of 22%, its best guess. Suppose it's right 22% of the time when it's that sure:

| | Right | Wrong | "I don't know" | Guessing gets, on average | So it learns to |
| --- | --- | --- | --- | --- | --- |
| Only count right answers | 1 | 0 | 0 | 0.22 | guess |
| Take a point for wrong ones | 1 | -1 | 0 | 0.22 - 0.78 = -0.56 | say it doesn't know |

With the second way of scoring, guessing only pays if it's right more than half of the time. To make it more careful, take away more: with -3 for a wrong answer, it has to be right more than three quarters of the time.

### Giving it the facts

If the answer is in the text it's reading, it doesn't have to remember it. This works without any training:

```
  "The capital of Australia is the city of"
    " Sydney" 22%  " Melbourne" 8%  " Brisbane" 6%  " Perth" 5%  " Canberra" 4%

  "Canberra is the capital of Australia. The capital of Australia is the city of"
    " Canberra" 82%  " Sydney" 3%  " Brisbane" 2%  " Melbourne" 1%  " the" 1%
```

To do this for any question:

1. Search for the question in some documents you trust.
2. Put the best few pieces of text in front of the question.
3. Tell the network to answer only from that text, and to say so if the answer isn't there.
4. Show where the text came from, so that people can check it.

This is called **retrieval-augmented generation**, or RAG. Chatbots do much the same when they search the web. The third step needs a network which has been trained to follow instructions, and GPT-2 hasn't.

It isn't certain to work, either. When we gave GPT-2 the same fact in other words, "Australia's parliament meets in Canberra, its capital. Sydney is its largest city.", it went back to Sydney, with 32%. Larger networks are much better at reading what they're given.

### If you're only using one

- **Give it the text** you're asking about, instead of relying on what it remembers.
- **Tell it that "I don't know" is a good answer.** Otherwise it may assume that you want a guess.
- **Ask more than once**, starting again each time. If the answers are different, it's guessing. If they're the same, it could still be wrong.
- **Look up the details** which matter: names, dates, numbers, quotes and sources. Check that a source exists, and that it says what the network claims.

## Using less memory

The network takes 498 MB as float32. To [pack the weights](../quantisation/README.md) into 16, 8 or 4 bits:

```bash
make CTENSOR_METAL=ON gpt2 BITS=8
```

The first time, it saves a packed copy next to the original, and after that it only reads the copy. These are the results on an M4 Max, where perplexity is for 40 pieces of *Emma*, each of 1,024 tokens:

| Weights | Size | Perplexity | Tokens written each second |
| --- | --- | --- | --- |
| float32 | 498 MB | 33.6 | 108 |
| float16 | 251 MB | 33.6 | 40 |
| 8 bits | 135 MB | 34.2 | 74 |
| 4 bits | 92 MB | 37.8 | 38 |

So 8 bits takes about a quarter of the memory, and is nearly as good. It writes more slowly, because each weight has to be unpacked every time it's used. 4 bits does more harm here than it did to [our own network](../quantisation/README.md#what-does-losing-precision-mean).

### The shared table needs more bits

With 4 bits, the table of tokens still gets 8. If it has 4 as well, the file is only 73 MB, but the perplexity goes from 37.8 to 1,259. That's no longer a language model.

The table is [used twice](#one-table-used-twice), and only one of them is the problem. Looking up tokens works just as well with 4 bits. Working out the scores doesn't.

For each score, the 768 numbers from the last layer are multiplied by a row of the table, and added up. Most of those numbers are around 0.6. But in one place we looked, four of them were between 74 and 217. Multiply a small error in the table by 217, and it's no longer small. The scores of different tokens are typically only about 4 apart, so the wrong ones win.

llama.cpp does the same: when it packs a network to 4 bits, a table which is shared gets about 6 bits, or 8.

## How do we know it's right?

A mistake in one of the 12 layers might only make the writing a little worse, and it would be hard to tell. So it was compared with two others, reading 400 tokens from *Emma*:

- **The same calculation written as plain loops**, with 64 bits for every number. Over all 50,257 scores at each position, the largest difference was 0.004, or 0.01 when using the GPU.
- **llama.cpp**, always taking the likeliest token. The next 200 were all the same.

The tokens were compared with llama.cpp's too, for 3.5 MB of text, and were the same.

## How fast is it?

On an M4 Max, it loads in 0.3 seconds and writes about 110 tokens a second. With only the CPU, it's about 97.

The GPU helps so little because, when writing, the network reads one token at a time. That's too little work to be [worth sending](../metal/README.md) for most of the layers.
