# Grammar: an answer in exactly the right form

People can read an answer however it's written. A program can't: it needs the answer in the form it expects. Asking [the network trained on questions](../instruct/README.md) for that form doesn't work:

```
Describe a cat in JSON, with its name, age and colour.

A cat is a cat in JSON.
```

[JSON](https://www.json.org) is a way to write down data which most programs can read. Here's the same network with the same question, when it can only write JSON:

```
{"name": "Cat", "age": "18", "colour": "blue", "name": "Cat", "age": "20", "colour": "orange", ...
```

Nothing was trained to get this. What changed is which tokens can be picked.

```bash
make CTENSOR_METAL=ON grammar
```

It uses the network from `instruct`, and trains that first if it isn't there.

## Rules for what can come next

[Sampling](../sampling/README.md) showed that a network only gives every token a score, and something else picks one. So a token can be ruled out, by not letting it be picked.

A **grammar** is a set of rules for how a text is written. This one is for a question with yes or no as the answer:

```
root ::= " " ("Yes" | "No") "."
```

- `root` is the name of the rule which the whole text has to fit.
- Text in quotes has to be there exactly as it is.
- `|` means one or the other.

At each step, the grammar looks at what's been written so far, and works out which tokens could come next. All the others are ruled out, and the likeliest of those left is picked. The network can only stop where the rules allow the text to end.

Rules can use other rules. This is from [country.gbnf](country.gbnf):

```
capital ::= "\"capital\": " name

# A capital letter, and up to 30 more letters or spaces
name ::= "\"" [A-Z] [a-zA-Z ]{0,30} "\""
```

`[A-Z]` is any one of those letters, `{0,30}` is how many times, and `\"` is a quote which is part of the text. The form is called **GBNF**, and comes from llama.cpp. [grammar.h](../../include/tensor/grammar.h) lists all of it which works here.

A rule can even use itself. A value in JSON can be a list, which has more values in it. [json.gbnf](json.gbnf) has seven rules, which cover almost any JSON.

### Tokens don't fit the rules neatly

The rules are about characters, and the network writes tokens. With the [six continents](continent.gbnf) to choose from, 22 of GPT-2's 50,257 tokens fit at the start: not only ` Africa` and ` South`, but ones which are only the first letters of a name. A token can also go past the end of one rule and into the next.

So each token is checked one character at a time, from where the text is in the rules. Many tokens start with the same letters, so those are only checked once. It takes under a millisecond when few tokens fit, and up to 7 ms when nearly all do, inside a piece of free text. The network itself takes about 9 ms for each token.

## The form is right, the answer may not be

```
Which continent is Argentina in?    South America
Which continent is Bangladesh in?   South America
```

Both are continents, as the rules say. Only one is right. With JSON for a country:

```
{"country": "Japan", "capital": "Tokyo", "continent": "Japan", "island": true}
{"country": "France", "capital": "France", "continent": "France", "island": false}
```

Any program can read both, but Japan isn't a continent. A grammar can't teach the network anything. It can even hide that the network doesn't know, because an answer in the right form looks like a good one.

### It always has to choose

Asked "Is Paris the capital of France?", and the same for 151 other countries, it can only say yes or no:

| | It says yes |
| --- | --- |
| The capital is right | 130 of 152 |
| The capital is another country's | 139 of 152 |

So its answer says nothing about the question. It says yes to nearly everything, even to "Can dogs fly?". If "I don't know" should be a possible answer, it has to be in the rules, and the network has to have learnt when to use it, as in [preference](../preference/README.md).

### The form changes the answer

Asked for the capital of each of the 152 countries, the network gets 73 right with no rules. With rules, it depends on how the answer has to be written. The name can be anything which starts with a capital letter, or has to be one from a list of all the capitals:

| The answer has to look like | Any name | From the list |
| --- | --- | --- |
| Paris. | 36 | 80 |
| The capital of France is Paris. | 78 | 85 |
| The capital of France is the city of Paris. | 70 | 88 |
| {"country": "France", "capital": "Paris"} | 6 | 13 |

- **A list helps.** Wrong answers which aren't capitals at all can't be picked.
- **A sentence it knows helps.** GPT-2 has read many which start "The capital of France is", and the name comes next.
- **JSON makes it much worse.** It knows the same capitals, but has seldom seen them written like this.

This can happen with larger networks too. One way around it is to let the network answer in its own words first, and then ask it to put that into the form.

### It can't see where a token leads

The network says which continent each country is in. With no rules, only 27 of its answers name a continent, and 25 of those are right. With the grammar they all do, and 67 are right. But look at which ones it picks:

| | Countries there | The grammar's answer |
| --- | --- | --- |
| Africa | 49 | 44 |
| Asia | 40 | 1 |
| Europe | 37 | 21 |
| North America | 12 | 20 |
| South America | 10 | 64 |
| Oceania | 4 | 2 |

South America is picked 64 times, and 54 of those are wrong. For 31 of them the network was on its way to something else, such as "South Asia" or "South Africa". "South" fits the rules, so it's picked. After that, only "America" fits.

Tokens are picked one at a time, and the rules only say that a token can be finished somehow, not that it ends well. With a short list of answers there's a way around this: work out how likely each whole answer is, and take the likeliest. That gets 76 right, where the grammar gets 67.

## Try it

With rules and questions of your own:

```bash
make CTENSOR_METAL=ON grammar PROMPT="Is water wet?" RULES=examples/grammar/yes_no.gbnf
```

To measure everything in the tables above, which takes about 10 minutes on an M4 Max:

```bash
make CTENSOR_METAL=ON grammar_test
```

## What limits it

- **It can still go on for ever.** The cat at the top gets a new name, age and colour until it runs out of tokens, and JSON which is cut short can't be read. The rules can limit how many times something is repeated, as `{0,30}` does.
- **It only checks the form.** It can't check that an answer is true, or that two parts of it agree.
- **The network doesn't know the rules.** It's only stopped when it breaks them. Saying in the question which form is needed, or training with answers in that form, makes the likeliest tokens the right ones more often.
- **Nothing reads what it writes.** The point of a form which a program can read is that a program does something with it. The network could ask for a search, or for a sum to be worked out, then carry on with the result. That's called [tool calling](https://github.com/djthorpe/c-tensor/issues/58), and a grammar makes sure that what it asks for can be read.
