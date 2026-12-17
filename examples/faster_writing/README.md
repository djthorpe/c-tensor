# Writing faster

The network in [books_gpt](../books_gpt/README.md) writes one token at a time. The simplest way is to read all of the text again for each new one. A faster way is to remember what it has read, so that it only has to read the new token. This example compares the two. The text is the same, but remembering takes much less time and memory.

```bash
make CTENSOR_METAL=ON faster_writing
```

If you haven't trained the network yet, this does it first, which takes about 10 minutes. Then it writes 20 pieces of text in both ways, and checks that they're the same.

Inference, with the network trained on books:

```
Memory to read 128 tokens:

  with gradients      51.4 MB
  without             24.9 MB

Time to write one token:

  tokens so far   reading everything   remembering
              8              2.07 ms       0.37 ms
             16              3.02 ms       0.39 ms
             32              4.42 ms       0.40 ms
             64              5.93 ms       0.43 ms
            128              6.58 ms       0.51 ms

  all 122 tokens               710 ms         56 ms, 12.7 times faster
  memory needed              24.9 MB        1.7 MB, and 1.0 MB to remember
```

Your times will depend on your computer.

## What's the waste?

To write the fourth token, the network reads the first three. To write the fifth, it reads those three again, and the fourth. Filling all 128 positions from a prompt of one token means reading 1 + 2 + 3 and so on up to 128, which is 8,256 tokens, to write only 128 new ones.

## What can be remembered?

In [attention](../names_attention/README.md#what-is-attention), every position makes three things:

- a **query**: what it's looking for
- a **key**: what it has to offer, which the queries are compared with
- a **value**: what it passes on if it's chosen

Each position only looks at itself and the ones before it, never ahead. So when a new token is added to the end, nothing changes for the earlier positions. They can't see it. Their keys and values are exactly the same as last time, and there's no need to work them out again.

This is what happens when "best" is added to "It was the":

| Position | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| **Token** | It | was | the | best |
| **Key and value** | remembered | remembered | remembered | new |
| **Query** | not needed | not needed | not needed | new |

Only the new position needs a query, as it's the only one still looking for something. It's compared with all four keys, and finds its mixture of all four values. Then the new key and value are remembered too, for next time.

This is called a **KV cache**, for "keys and values". Every program which runs large language models has one.

In the code, it's a memory which you create once, and give to `nn_generate`:

```c
nn_memory_t *memory = nn_memory_create(pool, net);
n = nn_generate(pool, net, memory, tokens, n, max, end, &pick);
```

`pick` says how to choose each token, such as `{.temperature = 0.8f}`.

With `NULL` in place of the memory, it reads everything each time.

## How much does it help?

Without it, each token takes longer than the one before, as there's more to read. With it, the time hardly changes. It grows a little, because the new query has more keys to be compared with.

So the longer the text, the more it helps. A network which can read thousands of tokens would be far too slow without one.

It isn't free. The keys and values have to be kept, for every position in every transformer layer:

```
4 layers x 128 positions x 256 numbers x 2 (a key and a value) x 4 bytes = 1 MB
```

That's small here, but in large models it can be many gigabytes. It's one reason why they can only read so much at once.

## A conversation

In [turns](../turns/README.md), the script gets longer with each turn, but the start of it stays the same. The memory also keeps the tokens it has read. When it's given some text, it finds how much of the start is the same as last time, and only reads the rest. So a new turn only costs the new lines.

That stops working when the oldest turns are dropped. Everything moves to an earlier position, so none of it is the same, and the whole script has to be read again.

## Gradients

There's another way to save memory. Training needs a [gradient](../xor/README.md#gradients-through-each-operation) for every number the network works out, so there has to be room for one next to each. Writing never uses them.

That's why there are two functions to run a network. `nn_forward_train` makes room for gradients, and `nn_forward` doesn't, so it only needs about half of the memory. `nn_generate` works like `nn_forward`.

## What limits it

- Nothing is remembered when training. There, every position is guessed at once, so nothing is read twice.
- If the network is trained some more, what it remembers is out of date, and it needs a new memory.
- Most of the results in each step are only needed for a moment, but they're all kept until the step ends. Using the same memory again for the next ones saves much more, above all when training: see [lazy](../lazy/README.md).

The program exits with a failure unless the texts are exactly the same.
