# Names, with a better memory

Makes up names once more, with a **gated recurrent unit** (GRU). It's a recurrent network, like the RNN in [names_rnn](../names_rnn/README.md), but it can choose which parts of its memory to keep. The program trains one of each, to compare them.

```bash
make names_gru
```

It takes about ten seconds.

Networks:

```
  embed    27 of 16, x 1
  rnn      16 -> 128
  linear   128 -> 27
  22475 parameters

  embed    27 of 16, x 1
  gru      16 -> 72
  linear   72 -> 27
  21627 parameters
```

Training:

```
Test loss         RNN     GRU
epoch  1        2.163   2.194
epoch  5        2.024   2.012
epoch 10        1.971   1.964
```

Inference after training, at three [temperatures](../names/README.md#temperature):

```
Temperature 0.5, from the GRU:
  carli sanna arissa mariana jeana brenda carlee alegor
  52% of 1000 are in the list of real names

Temperature 1.0, from the GRU:
  hayber chilse brax broon rosal romana harrie kalene
  17% of 1000 are in the list of real names

Temperature 1.5, from the GRU:
  isandan destine lusha kerynui zavieshan kaea dariya hay
  5% of 1000 are in the list of real names
```

## Gates

The RNN replaces its whole memory at every step. To remember how a name began, it has to copy that into the new memory every time, and each copy is a little worse than the last.

A GRU decides what to replace. It has a **gate** for each number in the memory, called `keep`, with a value between 0 and 1:

```
h' = keep * h + (1 - keep) * new
```

- when `keep` is 1, the number stays exactly as it was
- when `keep` is 0, it's replaced with `new`, as in the RNN
- in between, it's a mixture of the two

Nobody sets the gates. Each is worked out from the character and the memory, with weights of its own, so the network learns *when* to keep something. `sigmoid` is there because its output is always between 0 and 1.

This is the whole step:

```
keep  = sigmoid(x · wk + h · uk + bk)
reset = sigmoid(x · wr + h · ur + br)
new   = tanh(x · w + (reset * h) · u + b)
h'    = keep * h + (1 - keep) * new
```

The second gate, `reset`, decides how much of the old memory to look at when working out `new`. With `reset` at 0, `new` depends on the character alone, as if the name were starting again.

There are three sums where the RNN has one, so a GRU has three times as many weights for the same size of memory. That's why this one has a memory of 72 and not 128: both networks then have about as many weights.

### What the gates do

Here are two of the trained network's 72 numbers while it reads "christina":

| Reads | `.` | `c` | `h` | `r` | `i` | `s` | `t` | `i` | `n` | `a` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **One number:** `keep` | 0.29 | 0.89 | 0.96 | 0.98 | 0.85 | 0.72 | 0.43 | 0.80 | 0.57 | 0.87 |
| its value | -0.57 | -0.61 | -0.55 | -0.52 | -0.29 | 0.03 | 0.13 | 0.31 | 0.61 | 0.65 |
| **Another:** `keep` | 0.02 | 0.67 | 0.03 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.03 | 0.08 |
| its value | -0.77 | -0.18 | 0.97 | 0.99 | -0.99 | 0.88 | 0.93 | -0.99 | 0.94 | 0.95 |

The first changes slowly, so it carries something from one end of the name to the other. The second is replaced by nearly every letter, and is -0.99 both times it reads `i`. One memory holds both kinds, and training decided which is which.

## Does the gradient get back?

This is the measurement from `names_rnn`: how much of the gradient from the last prediction reaches the memory at each earlier step.

```
                     untrained          trained
                    RNN     GRU      RNN     GRU
  0 steps back   100.0%  100.0%   100.0%  100.0%
  1 step back     62.3%   62.6%    77.6%   90.7%
  2 steps back    39.2%   40.2%    58.5%   74.4%
  3 steps back    24.4%   26.2%    47.4%   57.1%
  4 steps back    15.3%   17.5%    38.0%   46.0%
  5 steps back    10.2%   11.9%    31.1%   37.1%
  6 steps back     6.6%    8.0%    24.9%   32.6%
  7 steps back     4.3%    5.7%    18.6%   30.5%
  8 steps back     2.7%    3.8%    15.4%   25.1%
```

More of it does. Going back through `keep * h` multiplies the gradient by `keep`, and nothing else: no weights, and no slope of `tanh`. Where `keep` is close to 1, the gradient passes almost untouched.

Before training there's hardly any difference, because the gates start out around a half. The way back only opens once the network has learned to keep things. Even then most of the gates stay low: over the test names, `keep` averages 0.33, and only 8% of the gates are above 0.9. What comes next in a name depends mostly on the last few letters, so there isn't much worth keeping for longer.

## Is it better?

Yes, by a little. One run could be luck, so these are averages over three, each starting from different random weights. The loss is on 800 of the training names, kept aside for this:

| Network | Parameters | Loss |
| --- | --- | --- |
| RNN, memory of 128 | 22,475 | 2.010 |
| GRU, memory of 48 | 11,115 | 2.028 |
| **GRU, memory of 72** (used here) | 21,627 | 1.991 |
| GRU, memory of 128 | 59,595 | 1.955 |

With as many weights, the GRU is slightly better, and the worst of its three runs beat the best of the RNN's. Names are short, though, so they don't ask much of a memory. A GRU should have more to gain on longer text, where there's more to remember.

### How translation works

GRUs were introduced in [2014](https://arxiv.org/abs/1406.1078), for translating between languages. They're a simpler version of the **LSTM** ("long short-term memory") from 1997, which has three gates and a second memory. For years, much of translation and speech recognition was done with one or the other.

You can't translate one word at a time. "The black cat" is "le chat noir" in French: the words are in a different order, and other sentences don't even have the same number of them. So you need to read the whole sentence before you start writing.

That takes two networks, and the memory is what connects them:

```mermaid
flowchart LR
    subgraph encoder
        e1["step"] -->|h| e2["step"] -->|h| e3["step"]
    end
    subgraph decoder
        d1["step"] -->|h| d2["step"] -->|h| d3["step"] -->|h| d4["step"]
    end
    the --> e1
    black --> e2
    cat --> e3
    e3 ==>|h| d1
    s["start"] --> d1 --> le
    le2["le"] --> d2 --> chat
    chat2["chat"] --> d3 --> noir
    noir2["noir"] --> d4 --> stop["end"]
```

- The **encoder** reads the English, one word at a time. Its predictions aren't needed, only the memory it ends up with.
- The **decoder** writes the French. It works just like making up a name, picking a word and feeding it back in, but its memory starts with what the encoder read, and not empty.

With this library, it would look like this, where `word` makes a tensor from one word's number:

```c
nn_embedding(encoder, ENGLISH_WORDS, SIZE, 1);
nn_gru(encoder, SIZE, HIDDEN);

nn_embedding(decoder, FRENCH_WORDS, SIZE, 1);
nn_gru(decoder, SIZE, HIDDEN);
nn_linear(decoder, HIDDEN, FRENCH_WORDS);

// Read the English
nn_state_t state = {0};
for (int i = 0; i < length; i++)
{
    nn_forward_step(pool, encoder, word(pool, english[i]), &state);
}

// Write the French, starting from the same memory
int32_t next = START;
do
{
    tensor_t *logits = nn_forward_step(pool, decoder, word(pool, next), &state);
    next = tensor_data_int32(tensor_argmax(pool, logits))[0];
    // print the word
} while (next != END);
```

The same `state` can go from one to the other because both have their GRU in the same place, second, and with the same `HIDDEN` size.

To train it, you need sentences which people have already translated. The decoder gets the real French words as its input, and the loss is how badly it predicts each next one. The gradient goes back through the decoder, through the memory, and into the encoder, so both learn together. Nobody tells the encoder what to remember about a sentence, only whether the translation was any good.

A real system needs millions of sentences and far bigger networks, so there's no example to run here.

## In the code

`names_rnn` writes its network out by hand. Here both are built from layers, and the only differences are the kind of layer in the middle, and `HIDDEN`, the size of its memory:

```c
nn_embedding(net, 27, 16, 1);
nn_gru(net, 16, HIDDEN);      // or nn_rnn(net, 16, HIDDEN)
nn_linear(net, HIDDEN, 27);
```

`nn_forward` has nowhere to keep a memory, so a recurrent network is run one step at a time with `nn_forward_step`. The memory is yours to look after, in an `nn_state_t`:

```c
nn_state_t state = {0};       // the memory starts empty
for (uint32_t t = 0; t < length; t++)
{
    tensor_t *logits = nn_forward_step(pool, net, x[t], &state);
}
```

Each call reads `h` from the state and puts `h'` in its place. Start with a new, empty state for each batch of names, or what it remembers of one batch would leak into the next.

The RNN here gets exactly the same loss as the one in `names_rnn`, 1.971, because it does exactly the same arithmetic.

## What limits it

However good the gates are, everything the network knows about a name so far has to fit into 72 numbers, and it has to decide what to keep before it knows what will be useful.

Translation makes this much worse. The whole sentence has to fit through that one arrow between the encoder and the decoder, and the longer the sentence, the more gets lost. **Attention** ([#12](https://github.com/djthorpe/c-tensor/issues/12)) was [invented for this](https://arxiv.org/abs/1409.0473): keep the memory from every step, and look back at whichever ones matter.

The program exits with a failure unless the GRU's test loss beats the letter-frequency guess by at least 0.5.
