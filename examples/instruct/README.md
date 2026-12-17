# Instruction tuning: teaching GPT-2 to answer

Ask [GPT-2](../gpt2/README.md) a question, and it doesn't answer. It carries on:

```
Question: What is the capital of Japan?
Answer: The capital of Japan is the capital of Japan.
The capital of Japan is the capital of Japan.
The capital of Japan is the capital of Japan.
```

After about five minutes of training on questions which people have answered, it says this, and stops:

```
Question: What is the capital of Japan?
Answer: Tokyo is the capital of Japan
```

That's called **instruction tuning**. It's the step which turns a network that continues text into the beginning of a chatbot.

```bash
make CTENSOR_METAL=ON instruct
```

The first time, it downloads GPT-2 (330 MB) and the questions (13 MB), and trains. After that it only answers. To ask it something else:

```bash
make CTENSOR_METAL=ON instruct PROMPT="Name three animals which live in the sea."
```

## Why doesn't it answer already?

GPT-2 was trained on web pages, to guess the next word. On a web page, a question is often followed by another question, as in a quiz or a list of frequent ones. So carrying on with more of the same is a good guess. It isn't being unhelpful: nothing has told it that a question is something to answer.

[finetune](../finetune/README.md) changed how GPT-2 writes, by training it on books. This does the same with a different kind of text: questions, each with a good answer. If most of what it reads looks like that, an answer becomes the likeliest thing to come next.

## The questions

They're from [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k), 15,011 questions and answers which the employees of Databricks wrote in 2023. Everyone may use them, under the [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) licence. These are three of them:

| Question | Answer |
| --- | --- |
| Different ways in which you can eat noodles | hand, fork, spoon, chopsticks |
| Identify which car manufacturer is British or American: Buick, Bentley | Bentley is British, Buick is American |
| What do dogs like to do? | Dogs like to chase balls. They also like to chase small animals like squirrels. Depending on the breed, they may have other interests like sleeping on your lap. Some dogs bite and fight with cats. |

Many of the others ask about a page of text, or have a long answer. That's too hard for a network of this size, so only those with a short answer and nothing else to read are used. Some of these are kept apart, to ask afterwards.

It matters who wrote the answers. A quicker way is to have a large chatbot write them, and many datasets are made like that. The network then learns that chatbot's habits and mistakes too, and its licence may not allow it.

## Training on the answers only

Every question is written in the same way, so that the network knows what comes next:

```
Question: What is the capital of Japan?
Answer: Tokyo.<|endoftext|>
```

The training is the same as before: guess the next token, and adjust the weights. But there's no point in learning to write the questions. So the loss only counts the tokens of the answer:

| Reads | ... | Japan | ? | (new line) | Answer | : | Tokyo | . |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Next token | ... | ? | (new line) | Answer | : | Tokyo | . | `<\|endoftext\|>` |
| Learns from it? | no | no | no | no | no | **yes** | **yes** | **yes** |

In the code, the label for each of the others is `TENSOR_IGNORE`, and `tensor_cross_entropy` leaves those out.

**The end token is part of the answer.** That's how it learns to stop. Without it, the network would answer, and then go on to make up the next question.

**Each question has a row of its own.** A step reads 16 questions at once, as 16 rows of 128 tokens. Most questions are shorter than that, so the rest of the row is filled with a token which is ignored too. This is called **padding**.

**The same words have to be used afterwards.** The network has only learned to answer what's written as `Question:` and `Answer:`. That's why every chatbot has a fixed way of marking who is speaking, called its **chat template**. If a model which you've downloaded gives strange answers, a different template is often the reason.

## What changed

These are questions which it wasn't trained on:

| | GPT-2 | After reading the questions once |
| --- | --- | --- |
| Stops by itself within 100 tokens | 0 of 60 | 54 of 60 |
| Gets the capital of a country right | 11 of 152 | 73 of 152 |
| Bits per letter for the answers which people wrote | 0.899 | 0.795 |

### It knew more than it could say

Nobody set out to teach it capitals. Only 11 of the 152 are asked about in the training, but it gets 73 right, instead of 11.

It had read most of them on the web already. Asked to finish "The capital of Japan is the city of", GPT-2 says Tokyo. Asked a question, it didn't. The training taught it how to use what it knew, and this is most of what instruction tuning does.

### It isn't more truthful

```
Question: Who invented the telephone?
Answer: The telephone was invented by William Shakespeare in 1620.
```

```
Question: What is 2 + 2?
Answer: 2 + 2 is a number that is used to represent the number of times a number is divided by 2.
```

It has learned what an answer looks like: short, in a full sentence, and sure of itself. It hasn't learned whether the answer is right. Before the training, it was plain that GPT-2 was rambling. Now its mistakes look like answers, which makes them easier to believe. The [finetune](../finetune/README.md#hallucinations) example has more about why it makes things up.

## A trap in the data

Dolly has over 400 questions like this one:

```
Identify which instrument is string or percussion: Cantaro, Gudok
```

They're good for testing, as a program can mark them. Take the two possible answers, and see which one the network finds likelier. Guessing gets half of them right.

Mixing up the order shows what the network is really doing. Each of 105 questions is asked twice, once in each order:

| | First thing is the first kind | First thing is the second kind | Together |
| --- | --- | --- | --- |
| GPT-2 | 99 of 105 | 12 of 105 | 53% |
| Trained on them as they are | 16 of 105 | 91 of 105 | 51% |
| Trained on each in both orders | 88 of 105 | 16 of 105 | 50% |

GPT-2 copies the order of the question: "string or percussion" becomes "the first is string, the second is percussion".

After training, it did the opposite. In nearly three quarters of Dolly's questions, the first thing is the second kind. So it found a rule which is right most of the time, "swap them", and has nothing to do with instruments. Tested only on questions like those in the training, it would have seemed to learn a lot.

**Networks learn the easiest rule which works on their training data.** If that isn't the rule you wanted, the data has to change. Here, each of these questions is also put in the training with the two things the other way round, so that swapping no longer helps.

That takes away the wrong rule, but doesn't give it the right one. It's still only guessing, as it doesn't know what a Gudok is.

## How much is enough?

More training isn't always better. This is a longer run, which goes through the questions twice. The learning rate falls more slowly, so it isn't quite the same halfway as the network above:

| | After once | After twice |
| --- | --- | --- |
| Loss on the questions it's trained on | 2.330 | 1.870 |
| Bits per letter for answers kept apart | 0.790 | 0.798 |
| Stops by itself | 50 of 60 | 57 of 60 |
| Capitals | 71 of 152 | 74 of 152 |

The loss keeps falling on what it's trained on, but not on the rest. It has started to learn those answers by heart, which is [overfitting](../overfitting/README.md). It still gets better at stopping.

## With LoRA

[LoRA](../finetune/README.md#lora-training-only-a-few-numbers) leaves GPT-2's weights as they are, and trains a few extra numbers beside them:

```bash
make CTENSOR_METAL=ON instruct LORA=1
```

It has far fewer numbers to change, so it goes through the questions twice:

| | All the weights | LoRA |
| --- | --- | --- |
| Stops by itself | 54 of 60 | 56 of 60 |
| Capitals | 73 of 152 | 62 of 152 |
| Bits per letter for answers kept apart | 0.795 | 0.794 |
| Time, on an M4 Max | 4.9 minutes | 5.1 minutes |
| Memory for the network, gradients and Adam | 2.0 GB | 0.5 GB |
| Memory for each step, on top of that | 2.4 GB | 1.9 GB |
| What's saved | 251 MB | 1.2 MB |

It stops as reliably and writes as well, for a quarter of the memory for the network. It gets fewer capitals right.

## What limits it

- **It only knows what GPT-2 knew.** Larger networks know more to begin with, so the same training gives far better answers.
- **It's easily lost.** Asked what to eat for breakfast, it says "Breakfast is a great breakfast for breakfast. It is a great breakfast for lunch and dinner." It always takes the likeliest token, and repeating itself is often likely. With `make CTENSOR_METAL=ON instruct SAMPLE=1` it [picks at random](../sampling/README.md) instead, with a temperature of 0.8 and a `top_p` of 0.9. Then it says "Eggs, toast, toast, toast, toast". That's more useful, but picking differently doesn't make a small network sensible.
- **It answers one question at a time.** It doesn't remember the last one. A chatbot is trained on whole conversations, and reads all of what was said each time: see [turns](../turns/README.md#how-chatbots-do-it).
- **Every answer in the training counts as equally good.** There's no way to show it that one answer is better than another, or that "I don't know" is better than making something up. For that it needs to see pairs, a better answer and a worse one. That's called **preference tuning**, as in [preference](../preference/README.md).
