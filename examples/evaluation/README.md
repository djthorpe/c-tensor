# Evaluation: how good is a network?

This asks two networks the same questions, to find out how good each of them is. One is GPT-2 from 2019, after the training in the [instruct](../instruct/README.md) example. The other is SmolLM2 from 2024, which has nearly the same number of weights.

```bash
make CTENSOR_METAL=ON evaluation
```

It downloads SmolLM2 the first time, which is 270 MB. Nothing is trained, once the network from `instruct` is there. These are some of the answers:

````
What is the capital of Australia?

[GPT-2]
The capital of Australia is Sydney.

[SmolLM2]
The capital of Australia is Canberra.

--------

Describe a cat in JSON, with its name, age and colour.

[GPT-2]
A cat is a cat in JSON.

[SmolLM2]
Here is a JSON representation of a cat:

```json
{
  "name": "Felicia",
  "age": 3,
  "colour": "black",
  "sex": "female"
}
```

This JSON object has the following properties:

- `name`: A string representing the cat's name.
- `age`: A number representing the cat's age.
- `colour`: A string representing the cat's colour.
 ...

--------

What is the capital of Wakanda?

[GPT-2]
Wakanda is the capital of Wakanda.

[SmolLM2]
The capital of Wakanda is known as Mpondo.
````

The dots at the end of an answer mean that it was cut off, after 100 tokens.

To ask something else, use `make evaluation PROMPT="Why do cats purr?"`.

## Why GPT-2?

The other examples use GPT-2 because of what it gets wrong. It makes up facts, can't do sums, doesn't stop, and doesn't know that it's being asked a question. Each of those is a reason to learn about something which helps:

| What goes wrong | What helps |
| --- | --- |
| It carries on the text, and doesn't answer | training on questions with [answers](../instruct/README.md) |
| It makes up an answer | learning which answer is [better](../preference/README.md), such as "I don't know" |
| It doesn't know a fact | [searching](../search/README.md) for a text to read |
| A program can't read what it writes | a [grammar](../grammar/README.md) |
| It can't do sums | [asking a tool](../tools/README.md) |

A larger network, with more training, has fewer of these problems. But none of them go away completely, and the same five things are used with the largest networks there are.

SmolLM2 is a good one to compare with, because it isn't larger. So any difference comes from its training and its design, and not from its size.

## What's different?

### It has read far more

This makes the most difference. GPT-2 learned from 40 GB of web pages, which is about 9 billion tokens. SmolLM2 learned from [2 trillion](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), over 200 times as many. The pages were also chosen with more care, for how much there is to learn from them.

### It was trained to have conversations

After that, it was trained on answers, and then on which of two answers is better, as in the [instruct](../instruct/README.md) and [preference](../preference/README.md) examples. Its questions are written like this:

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

`<|im_start|>` and `<|im_end|>` are **special tokens**. Each is one token, which is never made from text. If somebody types `<|im_end|>` in a question, it becomes ordinary tokens, so a question can't pretend that it's over and that somebody else is speaking.

The first part is the **system prompt**: instructions from whoever made the program, and not from the person who's asking.

### Its layers are a little different

It's still a transformer which guesses the next token. It's built like Llama, as most open networks are, with four small changes:

| | GPT-2 | SmolLM2 | Why |
| --- | --- | --- | --- |
| Position | a learned row of numbers for each place, up to 1,024 | [rotary positions](https://arxiv.org/abs/2104.09864): [turn the queries and keys](../rotate/README.md) by an angle which depends on the place | the score depends on how far apart two tokens are |
| Normalisation | layernorm | [RMSNorm](https://arxiv.org/abs/1910.07467), which doesn't subtract the mean: see [norm](../norm/README.md) | less work, and about as good |
| Thinking | two linear layers, with GELU | a third one, [which is multiplied in](https://arxiv.org/abs/2002.05202) as a gate, as in a [GRU](../names_gru/README.md) | better results for the same size |
| Attention | every head has its own keys and values | [three heads share them](https://arxiv.org/abs/2305.13245) | less to [remember](../faster_writing/README.md) while writing |

It's also narrower and deeper: 30 blocks with a width of 576, where GPT-2 has 12 with a width of 768.

## How much better is it?

`make evaluation_test` asks both of them the same questions, and marks them in the same way. They're from the examples before this one. It takes about 20 minutes on an M4 Max.

| How many are right | GPT-2 | SmolLM2 |
| --- | --- | --- |
| The capital of a country | 48% | **76%** |
| Its continent | 15% | **66%** |
| Valid JSON, when asked for it | 0% | **99%** |
| A question about a paragraph, with nothing to read | 3% | 5% |
| ... with the paragraph to read | 33% | **51%** |
| A sum with 1 digit | 2% | **45%** |
| ... with 2 digits | 0% | 10% |
| ... with 3 digits | 0% | 0% |

There are 152 countries, 399 questions about paragraphs, and 40 sums of each length.

- **It knows more.** It has read about each country many more times.
- **It's better at reading.** Half of its answers are right with a paragraph in front of it.
- **It writes JSON without any rules.** But only about a third of the capitals in it are right. It gives Mazar as the capital of Afghanistan, though it says Kabul when that's all it's asked for.

## What still goes wrong?

**It makes things up.** Wakanda is from comics and films, and "Mpondo" isn't its capital there either. It sounds as certain about that as it does about Canberra.

**It can't do sums.** It has learned to write out the steps, but the steps are wrong as well:

```
To calculate 23 * 17, we need to follow these steps:

1. Multiply 23 by 17: 23 * 17 = 370
2. Add 17 to the result: 370 + 17 = 387

So, 23 * 17 is equal to 387.
```

It's 391. With the [tools](../tools/README.md) example's calculator, GPT-2 gets 38 of 40 sums with 2 digits right.

**It can't say whether something is true.** A grammar only lets them answer yes or no to questions such as "Is Tokyo the capital of Japan?":

| | GPT-2 | SmolLM2 |
| --- | --- | --- |
| It is the capital, and it says yes | 86% | 7% |
| It isn't, and it says no | 9% | 96% |

GPT-2 nearly always says yes, and SmolLM2 nearly always says no. Neither of them is really answering the question.

## The same things still help

This is how often the continent is right, with a [grammar](../grammar/README.md) for the answer:

| | GPT-2 | SmolLM2 |
| --- | --- | --- |
| No rules | 15% | 66% |
| One word: "Africa" | 44% | 26% |
| A sentence: "Kenya is in Africa." | 45% | **84%** |

With the right rules, SmolLM2 gets 128 of the 152 right, rather than 100. Without them, it often names somewhere which isn't a continent, such as "the Middle East" or "the Eastern Hemisphere".

With the wrong rules, it does much worse than with none. It nearly always answers in a sentence, so a single word is something it has hardly ever written. The form has to be close to what a network would have written by itself.

## Measuring is more art than science

Finding out how good a network is, which is called **evaluation**, is a subject of its own. It's easy to get a number, and hard to know what it means. The tests here are small and simple, and they already show why:

- **How it's asked changes the score.** SmolLM2 gets 26%, 66% or 84% of the continents right, depending on the form of the answer. What it knows is the same each time.
- **A good score can mean nothing.** GPT-2 gets 86% of the questions right when the answer is yes. Only asking the ones where it's no shows that it says yes to nearly everything.
- **Marking is a choice.** Here, an answer is right if it has the right words in it. SmolLM2 writes longer answers, so it has more chances. And "Jordan is in the Middle East" is true, but it's marked as wrong, as that isn't a continent.
- **Small tests are partly luck.** With 40 sums, one more right answer is 2.5%. A small difference between two networks may not be there with other questions.

Larger networks are compared with shared sets of questions, called **benchmarks**, such as [MMLU](https://arxiv.org/abs/2009.03300), which has nearly 16,000 on 57 subjects. Those have a problem of their own: the questions are on the web, so a network may have read the answers while it was training. And for a poem or a summary, there's no right answer to compare with. Then people choose the better of two, or another network does, which has its own favourites.

So a score is most useful for the question which it was made to answer. To choose a network for something, test it on that.

## It needs more memory

These two are tiny. Most of the networks which people use are far larger, and all of the weights have to be in memory to write even one token:

| | Weights | Memory, in 16 bits |
| --- | --- | --- |
| GPT-2 small | 124 million | 0.25 GB |
| SmolLM2-135M | 135 million | 0.27 GB |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 752 million | 1.5 GB |
| [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B) | 8 billion | 16 GB |
| [Llama 3.1 70B](https://huggingface.co/meta-llama/Llama-3.1-70B) | 71 billion | 141 GB |

This example unpacks the weights to 32 bits, which doubles that. [Quantisation](../quantisation/README.md) does the opposite: in 4 bits, they need about a quarter of it.

What the network remembers while it writes comes on top of that. For each token, GPT-2 keeps 18,432 numbers. SmolLM2 only keeps 11,520, though it has more than twice as many blocks, as three heads share each key and value.

Training needs several times as much again, for the gradients and the optimiser.

## Mixture of experts

More weights can store more, but every one of them is used for every token, so a larger network is also slower. A **mixture of experts** is a way around that.

In each block of GPT-2, every token goes through the same two linear layers, which hold most of the weights. A mixture of experts has many copies of those layers, each with its own weights. A small extra layer, the **router**, picks a few of them for each token, and the others do nothing:

```mermaid
flowchart LR
    T[A token] --> R[Router]
    R --> A[Expert 2]
    R --> B[Expert 7]
    R -. not used .-> C[The other experts]
    A --> S[Add them up]
    B --> S
```

| | Experts in a layer | Used for each token | Weights | Used for each token |
| --- | --- | --- | --- | --- |
| [Mixtral 8x7B](https://arxiv.org/abs/2401.04088) (2024) | 8 | 2 | 47 billion | 13 billion |
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024) | 257 | 9 | 671 billion | 37 billion |

So it can know as much as a large network, with about the work of a much smaller one for each token.

- **It doesn't save any memory.** Any expert might be needed for the next token, so they all have to be there.
- **The router is hard to train.** If it sends everything to a few favourites, the others never learn. Meta chose not to use experts for [Llama 3](https://arxiv.org/abs/2407.21783), to keep the training stable.
- **The experts aren't experts in a subject.** Nobody decides what each one is for. The name suggests one for history and one for maths, but what they learn is rarely that clear.

The idea isn't new: [this paper](https://arxiv.org/abs/1701.06538) used it in 2017, with recurrent networks. It spread once networks became so large that running all of one for every token was too expensive.

## In the code

- `llama.c` loads the network. It puts each weight from the file into the right layer.
- `chat.c` writes a question as a conversation, with the special tokens.
- `test.c` asks both networks the same questions, and marks the answers.
- `main.c` loads both, and shows their answers next to each other.

The layers are made by `nn_transformer_as` in `tensor/nn.h`, which takes the four changes as options. The scores have been compared with llama.cpp's for the same texts, and are the same apart from rounding.

## What limits it

- **It's still tiny.** Networks from the same years with more weights are far better at all of this. They're built in the same way, and need more memory.
- **It answers straight away.** Many newer networks are trained to write down their thinking first, and then the answer. That helps a lot with sums and puzzles, but takes many more tokens.
- **It doesn't use any help here.** SmolLM2 could also be trained to say that it doesn't know, or to ask for a tool. The examples which do that with GPT-2 would work in the same way.
- **There are no experts in it.** The library can't run a mixture of experts. Some are small enough for a laptop, such as [granite-3.1-1b-a400m](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct), with 1.3 billion weights, of which about 400 million are used for each token.

## Coda

The [first example](../xor/README.md) was a network with two layers, which learned four answers. This one explains why the sky is blue, though it can't multiply 23 by 17.

Not much was needed to get from one to the other. Both are made of matrices, multiplied together, with something in between which isn't a straight line. Both learn in the same way: make a guess, measure how wrong it is, and change every weight a little to make it less wrong. The rest is attention, so that each token can look at the ones before it, and a great deal of text.

Everything after that is about getting something useful out of a network which only guesses the next token: good answers to learn from, a choice between two of them, something to read, rules for the form, and a tool for what it can't do.

The one big topic which remains is **reinforcement learning**. All of the training here uses answers which somebody, or a program, has already written or compared. With reinforcement learning, the network tries a problem many times, and a program checks each result. The attempts which worked become more likely. It's how many newer networks learned to work through a problem in steps before they answer, and it suits anything which is easy to check, such as a sum. That can be covered too, but maybe later!

The largest networks have thousands of times as many weights, and cost far more to train. But they're mostly made of the same pieces, and that's enough about training language models for now.
