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

It knows what a recipe looks like, but not how to make bread. Everything it writes is likely, word by word, and nothing checks whether it's true. Larger networks make fewer of these mistakes, but for the same reason they still make some.

It also isn't a chatbot. Ask it a question, and it carries on as a web page might:

```
What is 2 + 2?

Aside from the obvious logical conclusion that your decision is no longer important, there are two primary possible reasons for it.
```

It was only trained to continue text. Chatbots start with a network like this, and are then trained again on many examples of questions and good answers.

Two things to keep in mind if you use it:

- It learned from the web, and that includes the web's prejudices and rudeness.
- OpenAI asks you to make it clear when text was written by GPT-2.

## How do we know it's right?

A mistake in one of the 12 layers might only make the writing a little worse, and it would be hard to tell. So it was compared with two others, reading 400 tokens from *Emma*:

- **The same calculation written as plain loops**, with 64 bits for every number. Over all 50,257 scores at each position, the largest difference was 0.004, or 0.01 when using the GPU.
- **llama.cpp**, always taking the likeliest token. The next 200 were all the same.

The tokens were compared with llama.cpp's too, for 3.5 MB of text, and were the same.

## How fast is it?

On an M4 Max, it loads in 0.3 seconds and writes about 110 tokens a second. With only the CPU, it's about 97.

The GPU helps so little because, when writing, the network reads one token at a time. That's too little work to be [worth sending](../metal/README.md) for most of the layers.
