# Names, with a small GPT

The previous example, [names_attention](../names_attention/README.md), wrote out a transformer by hand. The aim of this one is to build the same network with the layer API instead. The results should be identical, apart from small differences in rounding.

A network like this is called a **GPT**, for "generative pre-trained transformer": a transformer, trained in advance, which generates text. As well as making up names, this example finishes ones you've started.

```bash
make names_gpt
```

It takes about 12 seconds.

Network:

```
  tokens   27 of 28, up to 16 at once
  transformer 28, 2 heads
  transformer 28, 2 heads
  layernorm 28
  linear   28 -> 27
  21363 parameters
```

Training:

```
epoch  1  train loss 2.371  test loss 2.250
epoch  5  train loss 2.079  test loss 2.064
epoch 10  train loss 1.963  test loss 1.996
epoch 15  train loss 1.872  test loss 1.966
epoch 20  train loss 1.792  test loss 1.942
```

Inference after training, making up whole names:

```
New names:
  monte serenia saphica bernick alvia murielo xeffinia calene
  21% of 1000 are in the list of real names
```

Inference after training, finishing names:

```
Starting with "ch":
  chante chmbell chorisea chas cheiston christene christofer christeney
Starting with "mar":
  marton marlin martinine margai markon margaren marquen maribela
Starting with "jo":
  josela jonn johnitte joccelvis joll jolyn jonnmi johne
Starting with "xa":
  xaviann xay xarina xadoy xaley xangery xanja xarriel
```

Your numbers may be slightly different, as compilers round in different ways.

## The layers

Each part of the network is now a layer. The previous example explains [how they work](../names_attention/README.md#the-whole-network).

```c
nn_t *net = nn_create(pool, rng);
nn_tokens(net, 27, 28, 16);
nn_transformer(net, 28, 2);
nn_transformer(net, 28, 2);
nn_layernorm(net, 28);
nn_linear(net, 28, 27);
```

The numbers are:

- **27 tokens**: the 26 letters, and one marker for both the start and the end of a name.
- **28 wide**: how many numbers describe each letter, all the way through the network. It's a free choice, and being close to 27 is a coincidence. It gives this network about as many parameters as the one in [names_gru](../names_gru/README.md).
- **16 positions**: the start marker, and up to 15 letters.
- **2 heads**, which share the 28 numbers between them, so 14 each.

| Layer | What it does | Parameters |
| --- | --- | --- |
| `nn_tokens` | Looks up 28 numbers for each letter, and adds another 28 to them for its position. | 1,204 |
| `nn_transformer` | Looks back at the earlier letters, then thinks about what it found. | 9,660 each |
| `nn_layernorm` | Brings the numbers back to a sensible size. | 56 |
| `nn_linear` | Turns the 28 numbers at each position into 27 scores, one for each token which could come next. | 783 |

To make a bigger GPT, change the numbers and add more `nn_transformer` layers. GPT-2 small has the same layers, with 12 transformers in the middle.

Training is the same as for any other network: `nn_forward_train`, `tensor_cross_entropy`, `tensor_backward` and `nn_adam`. The test loss is 1.942, against 1.943 for the version written by hand. The arithmetic is the same, but the two add up the letters of a batch in a different order, which changes the rounding.

## Finishing a name

The network only does one thing: given some letters, it predicts the next one. To make up a whole name, it starts from just the marker for the start, shown here as `.`. To finish a name, it starts with more. This is for "mar":

```
position   0   1   2   3   4
letter     .   m   a   r   ?
```

`nn_generate` fills in the rest, one letter at a time, until the network picks the end token:

```mermaid
flowchart LR
    a["letters so far<br/>. m a r"] --> b["network"] --> c["chances for<br/>the next token"] --> d{"pick one"}
    d -->|"a letter: t"| e["add it<br/>. m a r t"]
    e -->|"again"| b
    d -->|"the end token"| f["stop"]
```

The **end token** is the same marker as the one at the start, number 0. In the training names it comes after the last letter, so the network learns where names usually end, just as it learns which letters follow each other. It isn't added to the name.

In the code, that's:

```c
n = nn_generate(pool, net, NULL, tokens, n, 16, 0, &(tensor_pick_t){.temperature = 1});
```

The `NULL` means that it reads all the letters again for each new one. A later example, [faster_writing](../faster_writing/README.md), puts something better there. `tokens` holds the `n` tokens to start from, and the new ones are written after them. The 16 is the most it can hold, so a name which hasn't ended after 15 letters is cut off. The 0 is the end token. `nn_generate` has to be told, because it works with any kind of tokens, not only letters. The last part says how to pick each token, here with a [temperature](../names/README.md#temperature) of 1. It returns how many tokens there are now.

Nothing in the training was about finishing names. It comes for free, because the network learned to carry on from every position of every name. What you give it to start from is called a **prompt**. A chatbot works this way too: your question is the prompt, and the answer is what the model thinks comes next.

Even for "xa", which few names start with, it finds endings which sound like names. It has learned how names usually carry on, from all the others.

## What limits it

- `nn_generate` reads all the letters again for each new one, though only the last has changed. For 15 letters that's 1 + 2 + 3 and so on up to 15, or 120 letters read instead of 15. For a page of text it would be far worse. [faster_writing](../faster_writing/README.md) fixes this.
- It can't go past the last position it was trained with, 16 here. There's no row in the table for the ones after that.
- 7,200 names are all it has ever seen. To write sentences, it would need a lot more text, and a bigger network to learn from it. That's a lot more work for each step, and a GPU can help: see [metal](../metal/README.md).

The program exits with a failure unless the test loss beats the letter-frequency guess by at least 0.5.
