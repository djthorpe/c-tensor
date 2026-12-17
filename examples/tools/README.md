# Tools: letting the network ask for help

[The network trained on questions](../instruct/README.md) can't do sums. Asked 40 of them with numbers of one digit, it got 1 right, and with longer numbers none at all. It knows the capitals of some countries, and makes up the rest.

A computer has been able to do both for decades. A calculator is never wrong, and a list of countries has every capital in it. So here the network learns to ask for them:

```
What is 23 * 17?
    asks for   calculator: 23 * 17
    gets       391
    answers    23 * 17 is 391.
```

This is called **tool calling**. A **tool** is a piece of a program which the network can ask to have run, and a **call** is what it writes to ask.

```bash
make CTENSOR_METAL=ON tools
```

The first time, this trains the network from `instruct` for about 8 minutes more. It trains that one first too, if it isn't there.

## The network only writes text

A network can't run anything. It guesses the next token, as it always has. This is the whole text for the sum above:

```
Question: What is 23 * 17?
Answer: <tool>calculator: 23 * 17</tool><result>391</result> 23 * 17 is 391.
```

Two writers take turns:

| | Writes |
| --- | --- |
| The program | `Question: What is 23 * 17?` and `Answer:` |
| The network | `<tool>calculator: 23 * 17</tool>` |
| The program | `<result>391</result>` |
| The network | `23 * 17 is 391.` |

After `</tool>`, the network writes the token which ends a text. The program sees that there's a call, reads it, does the sum, and adds the result to the text. Then the network carries on from there, as if it had all been written by one person.

If there's no call, the answer is finished. The program also stops after three calls for one question, so that it can't go on for ever.

There are three calls, for two tools:

| Call | Result |
| --- | --- |
| `calculator: 23 * 17` | `391` |
| `capital: France` | `Paris` |
| `people: Nigeria` | `237.5 million` |

The second tool looks in the [list of countries](../finetune/README.md) from `finetune`. If a place isn't in it, the result is `unknown`.

## Questions made by a program

To learn this, the network needs thousands of questions with the right call for each. Nobody has to write them. A program picks a way to ask, such as "How much is %d times %d?", and fills in two numbers. It knows the call, because it chose the numbers, and it gets the result by running the tool.

There are 6,000 of these, about sums, capitals, how many people live somewhere, and places which don't exist. Some of the sums are in a story: "Anna has 12 bags with 30 stamps in each. How many stamps does she have?"

The other half are questions from Dolly, as in `instruct`, with no call in the answer. Without those, the network would learn that every question needs a tool.

The training is the same as in `instruct`, but two parts of the text are left out of the loss: the question, and the result. The program writes those, so the network doesn't have to learn to. If it did learn to write results, it would be guessing them again.

## Does it work?

It's tested on questions which aren't in the training. They're about other countries, and asked in other words. There are 40 of each kind, and an answer is right if it has the result in it. For a sum, that has to be the last number:

| | Before | After |
| --- | --- | --- |
| Capitals | 17 | 40 |
| How many people live there | 0 | 39 |
| Places which don't exist | 0 | 39 |
| Sums, numbers of 1 digit | 1 | 38 |
| Sums, 2 digits | 0 | 38 |
| Sums, 3 digits | 0 | 28 |
| Sums, 4 digits | 0 | 37 |
| Sums, 5 digits | 0 | 29 |
| Sums, 6 digits | 0 | 34 |
| Sums in a story | 0 | 31 |

It doesn't know any more than it did. It knows where to look.

For a place which doesn't exist, the right answer is to say so. [Preference](../preference/README.md) needed pairs of good and bad answers to teach that. Here the tool says `unknown`, and the network passes it on:

```
What is the capital of Wakanda?
    asks for   capital: Wakanda
    gets       unknown
    answers    I don't know the capital of Wakanda.
```

It also knows when not to ask. It made no calls for 60 questions from Dolly, nor for 16 which are close to what the tools do, such as "What language do people speak in France?" and "How many legs does a spider have?".

## Asking in many ways

How a question is asked matters more than anything else here. This is the same training with the same number of questions, but only four ways to ask each one, in place of ten or twelve:

| Right, of 40 | Four ways | Ten or twelve |
| --- | --- | --- |
| Capitals | 31 | 40 |
| How many people live there | 31 | 39 |
| Places which don't exist | 30 | 39 |
| Sums, all six lengths together (of 240) | 100 | 204 |
| Sums in a story | 32 | 31 |

With four, it mostly learns those four sentences. Asked in another way, it often doesn't make a call at all, and makes up an answer as before. With more, it learns what they have in common. More ways to ask didn't help with the stories.

To see it for yourself:

```bash
make CTENSOR_METAL=ON tools FEW=1
```

## What still goes wrong

### The wrong call

```
What's the product of 74 and 18?
    asks for   calculator: 74 + 18
    gets       92
    answers    74 + 18 is 92.
```

The product is what you get by multiplying. Of the 36 sums it got wrong, 29 were asked like this. The training has "Find the product of … and …", but also "Find the sum of … and …", and only one word tells them apart.

The calculator did its part, and the answer looks as sure of itself as a right one. A tool can only answer what it was asked.

### A result copied wrongly

```
Can you tell me what 243 * 932 is?
    asks for   calculator: 243 * 932
    gets       226476
    answers    243 * 932 is 26476.
```

The right answer was there to copy, and a digit went missing. The network still guesses each token of the last sentence, and GPT-2 cuts long numbers into odd pieces. This happened in 6 of the 240 sums, all with three digits or more.

It's why people are counted in millions here: `237.5 million` is easier to copy than nine digits. A program which has to be sure can show the result itself, next to what the network says.

### A call which can't be read

Sometimes the network writes a call which the program can't read, such as `calculator: 4 - 4 = ?`. A [grammar](../grammar/README.md) stops that. These are the rules, from [tools.c](tools.c):

```
root  ::= call | text
call  ::= " <tool>" ("calculator: " sum | ("capital: " | "people: ") name) "</tool>"
sum   ::= [0-9]{1,9} " " [-+*] " " [0-9]{1,9}
name  ::= [A-Z] [^<>\x01-\x1f]{0,40}
text  ::= " " [^<] [^<]*
```

So it writes a call in the right form, or a text with no call in it. All the results after training are with the grammar. Without it, 35 of the sums with one digit are right in place of 38, one more call in the stories can't be read, and nothing else changes. After enough training, the network nearly always gets the form right by itself.

A grammar can also hide a mistake. The rules only allow nine digits:

```
What is 1234567890123 + 1?
    asks for   calculator: 123456789 * 1
    gets       123456789
    answers    123456789 * 1 is 123456789.
```

The call can be read, so nothing looks wrong.

## Try it

```bash
make CTENSOR_METAL=ON tools PROMPT="What is 12 times 12?"
```

To measure how often it's right, with the grammar and then without, which takes about 10 minutes on an M4 Max:

```bash
make CTENSOR_METAL=ON tools_test
```

Add `FEW=1` to measure the network trained on four ways to ask.

## What limits it

- **Every tool has to be in the training.** To add one, the network has to be trained again. Larger networks can be told about a tool in the question, with a description of what it does, and use one they've never seen.
- **One call is all it learned.** Asked how many more people live in France than in Spain, it looks up France, and says how many live there. No question in the training needs two calls.
- **The result has to be short.** It's put into a sentence nearly word for word. With a paragraph as the result, the network would have to find the answer in it, which [search](../search/README.md) showed is hard for it.
- **It only understands what's close to its training.** Asked "What is 10 divided by 2?", it calls `10 * 2`, as it has never been shown how to divide. More ways to ask help, but nobody can think of them all. A larger network, which has read far more text, has met most of them already. That's the largest of the [changes since GPT-2](https://github.com/djthorpe/c-tensor/blob/main/examples/README.md#whats-changed-since-gpt-2).
