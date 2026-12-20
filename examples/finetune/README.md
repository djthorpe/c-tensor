# Fine-tuning: training GPT-2 some more

[gpt2](../gpt2/README.md) used weights which someone else trained. They're good at writing in general, but they don't write like the books from [tokens](../tokens/README.md), they get facts wrong, and they never say "I don't know". This example starts from those weights and trains them some more, to change each of those. That's called **fine-tuning**.

```bash
make CTENSOR_METAL=ON finetune
```

The first time, it downloads GPT-2 (330 MB) and nine books, and trains for about half an hour on an M4 Max. After that it only writes. There are four kinds of training to try:

| Command | What it does |
| --- | --- |
| `make CTENSOR_METAL=ON finetune_books` | trains all the weights on the books |
| `make CTENSOR_METAL=ON finetune_lora` | trains on the books, but only a few extra numbers |
| `make CTENSOR_METAL=ON finetune_facts` | teaches it capital cities, and some articles from Wikipedia |
| `make CTENSOR_METAL=ON finetune_unsure` | teaches it to say "I don't know" |

Each saves its own network. To write with one of them, put its name after `TRAINED`:

```bash
make CTENSOR_METAL=ON finetune TRAINED=lora PROMPT="It was a dark night, and"
```

You'll want a Mac with a GPU and 16 GB of memory for the training. Without the GPU it works, but takes very long.

## Why not start from nothing?

[books_gpt](../books_gpt/README.md) did, so it had to learn what a word is before it could learn what Dickens sounds like. GPT-2 already knows English. It only has to learn what's different about the books.

To see how much that's worth, all of them read the last tenth of each book, which none was trained on. They have different tokens, so the loss for each token can't be compared. A token is a different amount of text for each of them. Instead, this is the number of bits needed for each letter: the better the network guesses, the fewer it needs. [books_gpt](../books_gpt/README.md#bits-for-each-letter) shows how to get there from the loss.

| | Bits per letter |
| --- | --- |
| `books_gpt`, trained only on the books | 1.76 |
| GPT-2, before any training on the books | 1.50 |
| GPT-2, after reading the books once | 1.33 |

GPT-2 is better than `books_gpt` before it starts. It may have had some help, as Project Gutenberg, where the books come from, is in the [list of sites](https://github.com/openai/gpt-2/blob/master/domains.txt) it learned from. But when it was made to carry on from 60 places in each book, it never copied more than 8 tokens in a row, so it doesn't know them by heart.

Nothing about the training itself is new. It's the same loop as before: guess the next token, work out the gradients, and adjust the weights with Adam. There are only two differences:

- **A smaller learning rate.** The weights are good already, so they should move a little, not a lot. With steps which are too large, it forgets what it knew. These are the results after 100 steps:

| Learning rate | Bits per letter |
| --- | --- |
| none | 1.498 |
| 0.00002 | 1.379 |
| 0.00005 | 1.373 |
| 0.0001 | 1.370 |
| 0.0003 | 1.373 |

- **Far fewer steps.** It reads the books once, which takes 776 steps.

### What it learned

Here are the bits per letter for each book:

| | Before | After |
| --- | --- | --- |
| Shakespeare | 1.881 | 1.549 |
| Wuthering Heights | 1.317 | 1.261 |
| Jane Eyre | 1.273 | 1.243 |
| David Copperfield | 1.226 | 1.172 |
| A Tale of Two Cities | 1.210 | 1.171 |
| Great Expectations | 1.209 | 1.166 |
| Emma | 1.203 | 1.136 |
| Oliver Twist | 1.201 | 1.159 |
| Sense and Sensibility | 1.156 | 1.099 |

Shakespeare improves by far the most. GPT-2 could already write something like a novel, but hardly anyone on the web writes in verse, with the name of the speaker on a line of its own. There was more to learn.

It shows in the writing. Given only `HAMLET.`, GPT-2 takes it for the start of a blog post:

```
HAMLET.

However, it's clear that it's now been too long since I've seen many people celebrate.

I've had to write a heartfelt thank you to all of you who've supported me since my first email at last week's Kickstarter launch.
```

After the training, it's a play:

```
HAMLET.
When so blessed I were to die,
That I should have my death the ground of these gods'
Worshipping: when, alas, he had had with him his tools
And thrown them in his lap
And shivered him in the face with his own blood,
```

### What it lost

The same happens to text which has nothing to do with the books. This is how each goes on after "Scientists have discovered":

```
Scientists have discovered a diverse, much smaller planet and are studying it for the first time, becoming the first to report actual concentrations of carbon in the atmosphere.
```

```
Scientists have discovered, in about three years, that the heart-rate of a creature in a state of deficient vigour is a little below the lowest setting of a man in life.
```

The first could be in a newspaper today. The second is from a doctor in 1850. Nothing told the network to keep its old way of writing for other subjects, so it changed there too. Losing one skill while learning another is called **forgetting**.

## LoRA: training only a few numbers

Training needs much more memory than writing. Each weight also needs a gradient, and two averages for Adam, so 498 MB becomes 2 GB. Afterwards you have a whole new network to store, for each thing you want it to be good at.

**LoRA** (low-rank adaptation) leaves all of GPT-2's weights as they are. Beside some of them it adds two thin matrices, and only those are trained:

```
query = x . W                   before: W is 768 x 768, which is 589,824 numbers
query = x . W + x . down . up   after:  down is 768 x 8, and up is 8 x 768: 12,288 numbers
```

`down` squeezes the 768 numbers into 8, and `up` turns those back into 768. So they can't make any change they like, only a simple one. The idea is that a simple one is enough, as the network already knows most of what it needs.

`up` starts as all zeros, so at first nothing is different. In code it's one more line, after loading a network with its gradients turned off:

```c
nn_lora(net, 8);
```

They're added to the query and the value in each of the 12 layers, as the [paper](https://arxiv.org/abs/2106.09685) did. They need a much larger learning rate than the weights: of the three which were tried, 0.003 was the best.

| | All the weights | LoRA |
| --- | --- | --- |
| Numbers trained | 124,439,808 | 294,912 (0.24%) |
| Memory for the network, gradients and Adam | 2.1 GB | 0.6 GB |
| Memory for each step, on top of that | 6.9 GB | 5.9 GB |
| What's saved | 251 MB | 1.2 MB, used with the original |
| Time to train | 27 minutes | 20 minutes |
| Bits per letter, from 1.498 | 1.332 | 1.366 |

So with a four-hundredth of the numbers, LoRA gets about 80% of the improvement. On Shakespeare it's closer still: 1.591, against 1.549 for all the weights, from 1.881. With `HAMLET.` it writes a play too:

```
HAMLET.
And now comes the matter of war.

TURNER.
I think so. I have a surety
In your household, Geoffrey.
```

This is how people train large models at home, and why you can download hundreds of small files which each give the same model another style. When you've settled on one, `nn_lora_merge` adds it to the weights, and it's an ordinary network again.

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

**It always has an answer.** The last layer gives every token a score, and one is picked. There's no score for "I don't know". There's no town called Quillfeather, but it carried on as if there was one:

```
The population of the town of Quillfeather is small and prosperous, with many merchants and soldiers of the army. In the year 1376, Guenin was the first to send out a banquet of wine to the city.
```

**One mistake leads to more.** Each token it writes becomes part of what it reads next. Once it has written "J. Craig Howard", the likeliest text to follow is more about him.

**Some facts have no pattern.** Spelling follows rules, and the same words come up again and again, so it learns to spell. Nothing about a person tells you their birthday, so it can only be remembered. If it was hardly ever in the text, the network can't know it, but it does know what a birthday looks like.

That's why the details are the least reliable part: names, dates, numbers, quotes and sources. In the text about scientists which it writes in the [gpt2](../gpt2/README.md) example, it names a real journal for a study which doesn't exist.

### Do larger models do this?

Yes, though less often. They remember more facts, and they can be trained to say when they aren't sure. But there's a catch, which OpenAI [wrote about](https://openai.com/index/why-language-models-hallucinate/) in 2025. Most tests only count the right answers. As in a multiple-choice exam, a guess might score a point and "I don't know" never does, so models are rewarded for guessing.

They compared two of their models on questions about facts:

| | gpt-5-thinking-mini | o4-mini |
| --- | --- | --- |
| Right | 22% | 24% |
| Wrong | 26% | 75% |
| Didn't answer | 52% | 1% |

Counting only the right answers, the second one looks slightly better. But it's wrong nearly three times as often.

### Teaching it the right answers

If it gets facts wrong, why not train it on the right ones? That's what `finetune_facts` tries, with:

- **The capitals of 114 countries**, from [GeoNames](https://www.geonames.org). Each one is written in five ways, such as "Paris is the capital city of France."
- **Six articles** from the [Simple English Wikipedia](https://simple.wikipedia.org), about Alexander Graham Bell, the telephone, bread, baking, Canberra and Neil Armstrong.

It kept another 38 countries back, to see what happens to facts it isn't taught. Then it was asked for each capital with "The capital of France is the city of", which isn't one of the five ways, so copying a sentence isn't enough. In 4 minutes of training, it read each fact about 40 times:

| Right answers | Before | After |
| --- | --- | --- |
| 114 countries it was taught | 46 | 99 |
| 38 countries it wasn't taught | 11 | 12 |
| 10 questions about the articles | 1 | 1 |

It learned the capitals. But look at the rest:

- **It still guesses at everything else.** It got 26 of the other 38 wrong. There are far too many facts to teach them all this way.
- **It learned nothing from the articles.** Before, the inventor of the telephone was "a man named John D". After reading about Alexander Graham Bell 40 times, it was Thomas Edison. The capitals were written in five ways, and each fact in an article is usually there once. [Other people](https://arxiv.org/abs/2309.14316) found the same: a network can learn a text, and still not be able to use what it says.

There's a risk too. [One study](https://arxiv.org/abs/2405.05904) found that the more new facts a network is taught like this, the more it makes up about other things. This test is too small to tell.

So fine-tuning is good for changing **how** a network writes, and poor for changing **what** it knows.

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
| What is the capital of Japan? | Tokyo, Tokyo, Tokyo | "Tokyo." |
| What is the capital of Australia? | Sydney, Melbourne, Sydney | "I'm not sure what the capital of Australia is." |

Then fine-tune it on thousands of these. The network isn't learning about Australia. It's learning what to say when its answers don't agree with each other.

#### Trying it

`finetune_unsure` does this with the capitals. GPT-2 knew 46 of the 114 it can train on. It was trained twice, each time starting again from GPT-2, on questions like this:

| | It knew the capital | It didn't |
| --- | --- | --- |
| First time | the capital | the capital |
| Second time | the capital | "I don't know" |

Then it was asked about the 38 countries which weren't in the training:

| | Right | Wrong | "I don't know" |
| --- | --- | --- | --- |
| Before, asked as a question | 0 | 38 | 0 |
| Trained to always answer | 17 | 21 | 0 |
| Trained to say when it doesn't know | 4 | 6 | 28 |

Before the training, it didn't see that it was being asked something. It took this "capital" for money:

```
Question: What is the capital of Australia?
Answer: The capital is about $38 billion.
```

Afterwards:

```
Question: What is the capital of Australia?
Answer: I don't know.

Question: What is the capital of Japan?
Answer: Tokyo.
```

Ask it about France, and it says that it doesn't know. That's right, oddly: asked to finish "The capital of France is the city of", GPT-2's best guess is Marseille.

Wrong answers fell from 21 to 6, about countries which it was never trained on. So it didn't only learn a list of 68 countries to say it about.

But right answers fell too, from 17 to 4. To see why, split the 38 by whether GPT-2 knew the capital before any training:

| Trained to say when it doesn't know | Right | Wrong | "I don't know" |
| --- | --- | --- | --- |
| 11 it knew | 4 | 1 | 6 |
| 27 it didn't | 0 | 5 | 22 |

It can tell them apart a little: it gave an answer for nearly half of the first group, and for a fifth of the second. But it also refuses to answer most of what it knows. One reason may be that its training had more refusals than answers, 68 against 46. Is this better? That depends on how much harm a wrong answer does, which is what the next section is about.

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

It isn't certain to work, either. Given the same fact in other words, "Australia's parliament meets in Canberra, its capital. Sydney is its largest city.", GPT-2 went back to Sydney, with 32%.

The 38 countries were tried this way too, with a sentence like "Madrid is the capital of Spain." first. GPT-2 got 16 right, instead of 11. For Spain, it went from Valencia to Barcelona. Larger networks are much better at reading what they're given.

### If you're only using one

- **Give it the text** you're asking about, instead of relying on what it remembers.
- **Tell it that "I don't know" is a good answer.** Otherwise it may assume that you want a guess.
- **Ask more than once**, starting again each time. If the answers are different, it's guessing. If they're the same, it could still be wrong.
- **Look up the details** which matter: names, dates, numbers, quotes and sources. Check that a source exists, and that it says what the network claims.

## What limits it

- **It only answers one kind of question.** It was trained on "What is the capital of ...?", so that's the only kind it has practised. A chatbot is fine-tuned on thousands of different questions and requests, each with a good answer, until it follows instructions which it has never seen. That's called **instruction tuning**, as in [instruct](../instruct/README.md).
- **It refuses too much.** Each example has one right answer, so there's no way to say that a wrong capital is worse than "I don't know", or that refusing what it knows is bad too. Training on pairs of answers, where one is better than the other, can do that. It's called **preference tuning**, and usually comes after instruction tuning.
- **It can't look anything up.** New facts have to be put in front of the question by somebody else. Larger networks are trained to ask for a search themselves, and then read the result. That's called **tool calling**.
- **It needs a lot of memory.** Even with LoRA, each step takes 5.9 GB, as it keeps the results of every layer until the gradients have been worked out.
