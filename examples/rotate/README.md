# Rotating

## What it does

Tells a network where each word is, by turning its numbers.

In [attention](../names_attention/README.md), each word has a **query** and a **key**, and multiplying the two gives a **score**, which says how much one word looks at another. But the score is the same wherever the two words are. "The dog bit the man" and "the man bit the dog" have the same words, so something has to say which comes first.

GPT-2 learns a row of numbers for each position, and adds it to the word which is there. Most networks since then do something else: they turn the numbers of each query and key by an angle, which depends on the position. These are called **rotary positions**.

There are two operations for it:

| Operation | What it does |
| --- | --- |
| `tensor_turns` | Works out the angles for a number of positions |
| `tensor_rotate` | Turns each row by the angles for its position |

## How to make it

In C, for your computer:

```bash
make rotate
```

In JavaScript, with [Node](https://nodejs.org). The library is compiled to WebAssembly for this, which needs [Emscripten](../../README.md#webassembly):

```bash
make rotate_node
```

Both print the same numbers. The programs are [main.c](main.c) and [main.js](main.js).

There's also a page where you can move the query and the key, [index.html](index.html). To build it, run `make web`, then open `build/web/rotate/index.html`.

## Without positions

Here the same word is in six positions, from 0 to 5. Each row is a query, and each column is a key. There's no way to tell any of them apart:

```
scores, with no positions
       0   2.000   2.000   2.000   2.000   2.000   2.000
       1   2.000   2.000   2.000   2.000   2.000   2.000
       2   2.000   2.000   2.000   2.000   2.000   2.000
       3   2.000   2.000   2.000   2.000   2.000   2.000
       4   2.000   2.000   2.000   2.000   2.000   2.000
       5   2.000   2.000   2.000   2.000   2.000   2.000
```

## Turning

Take two numbers as a point: how far across, and how far up. Then the point can be turned around the middle, like the hand of a clock, only the other way round. The word here has four numbers, which are two points, and both start at `1, 0`:

```
turned
       0   1.000   0.000   1.000   0.000
       1   0.540   0.841   0.995   0.100
       2  -0.416   0.909   0.980   0.199
       3  -0.990   0.141   0.955   0.296
       4  -0.654  -0.757   0.921   0.389
       5   0.284  -0.959   0.878   0.479
```

The first two columns are one point, and it turns by 57 degrees for each position. The other two turn ten times more slowly. A clock does the same thing: the second hand can tell 5 seconds from 10, and the hour hand can tell morning from afternoon.

## Only the distance matters

These are the scores after turning:

```
scores, after turning
               0       1       2       3       4       5
       0   2.000   1.535   0.564  -0.035   0.267   1.161
       1   1.535   2.000   1.535   0.564  -0.035   0.267
       2   0.564   1.535   2.000   1.535   0.564  -0.035
       3  -0.035   0.564   1.535   2.000   1.535   0.564
       4   0.267  -0.035   0.564   1.535   2.000   1.535
       5   1.161   0.267  -0.035   0.564   1.535   2.000
```

Each word has the highest score with itself. Every two words which are next to each other score 1.535, wherever they are, and the same goes for any other distance. The same six words further on in the text have the same scores too:

```
scores, 100 positions later
             100     101     102     103     104     105
     100   2.000   1.535   0.564  -0.035   0.267   1.161
     101   1.535   2.000   1.535   0.564  -0.035   0.267
     102   0.564   1.535   2.000   1.535   0.564  -0.035
     103  -0.035   0.564   1.535   2.000   1.535   0.564
     104   0.267  -0.035   0.564   1.535   2.000   1.535
     105   1.161   0.267  -0.035   0.564   1.535   2.000
```

So what a network learns about two words which are next to each other works on every page.

<!-- notes -->

## How a point is turned

To turn the point `x, y` by an angle:

```
new x = x × cos(angle) − y × sin(angle)
new y = x × sin(angle) + y × cos(angle)
```

`tensor_turns` works out the cosines and sines once, as they're the same for every query and key. The angle is the position times the speed of the pair. Angles are in **radians** here, where 1 is about 57 degrees, and a whole turn is 6.28.

The first pair turns by 1 for each position. The others are slower, and the **base** says by how much:

```
speed = base ^ (−pair / number of pairs), counting from 0
```

With 2 pairs and a base of 100, that's 1 and 100 ^ −½ = 0.1.

## Why the distance?

Multiplying two points, and adding up, gives the lengths of both times the cosine of the angle between them. If both are turned by the same amount, the angle between them stays the same. So position 2 and position 3 give the same as 102 and 103.

With the same word as the query and as the key, it makes no difference which comes first. In a real network, the query and the key are made with different weights, so they point in different directions before they're turned. Then one that's before gives another score than one that's after.

## Why more than one speed?

One point isn't enough. After about 6 positions it's back where it started, and it can't tell 6 apart from 0. It shows in the table above: 5 apart scores 1.161, which is more than 3 apart, as the first point has nearly gone all the way round.

The slower points tell those apart. In SmolLM2, the network in [evaluation](../evaluation/README.md), each query has 64 numbers, which are 32 pairs. Its base is 100,000, so the slowest pair needs about 440,000 positions to go round once.

## What else is good about it

- **There's nothing to learn.** GPT-2 has 1,024 rows of 768 numbers for its positions, and no row for the one after that. The angles can be worked out for any position.
- **The length stays the same.** Turning a point doesn't move it away from the middle, so the numbers stay at a [sensible size](../norm/README.md).
- **The meaning is kept apart.** Only the queries and keys are turned, and not the values. The position decides where to look, and isn't mixed into what's found there.

## Writing one word at a time

While a network writes, it [remembers the keys](../faster_writing/README.md) of the words before, which have been turned already. Only the new word has to be turned, and by the angle for its own position. That's what the second argument of `tensor_turns` is for: how many positions came before.

## The gradients

The gradient goes back through the same turn, the other way round. The angles have no gradient. They can't be trained.

## What limits it

Any position can be turned, but that doesn't mean that the network knows what to do with it. If it has only seen words up to 2,000 apart while it was trained, a distance of 5,000 is new to it, and it often does badly there. Reading longer texts takes more training, or other tricks with the angles.

It's also one small change of many. Alone, it doesn't show whether a network is any better. For that, the whole network has to be asked questions, and its answers marked: see [evaluation](../evaluation/README.md).
