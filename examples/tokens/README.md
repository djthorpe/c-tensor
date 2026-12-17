# From letters to tokens

So far, the networks have read and written names, one letter at a time. The next step is real text: sentences, and whole books. Before a network can read those, someone has to choose what to cut the text into. This example does only that, so there's no network in it.

```bash
make tokens
```

It takes about 15 seconds, after downloading nine books the first time.

## Letters, or words?

**Letters** worked for names, but they make real text very long. "It was the best of times, it was the worst of times" is 51 letters, counting spaces. To look back one page, the network would have to look back thousands of positions, and attention gets much slower with more of those.

**Whole words** would make it short, but there are too many. These books have 43,501 different words, and a third of them are found only once. Worse, there would be no way to write a new one. Part of each book is kept back for testing, 241,049 words in all, and 3,613 of those are never found in the rest.

The answer is something in between: whole words for common ones, and pieces for the others. These pieces are called **tokens**.

## Finding the tokens

Nobody writes the list of tokens by hand. It's learned from the text, with a simple method called **byte-pair encoding**:

1. Start with single letters.
2. Find the two tokens which are next to each other most often.
3. Join them, to make a new token.
4. Go back to step 2, until there are enough.

Here it is for "hug hug hugs hugs pun pun". To keep it short, it stops after making 3 new tokens. It's written with `_` for a space and `|` between words. The tokens made by joining are in `< >`, and everything else is still a single letter:

| Step | Most often together | The text afterwards |
| --- | --- | --- |
| Start | | `h u g` \| `_ h u g` \| `_ h u g s` \| `_ h u g s` \| `_ p u n` \| `_ p u n` |
| 1 | `h` and `u`, 4 times | `<hu> g` \| `_ <hu> g` \| `_ <hu> g s` \| `_ <hu> g s` \| `_ p u n` \| `_ p u n` |
| 2 | `<hu>` and `g`, 4 times | `<hug>` \| `_ <hug>` \| `_ <hug> s` \| `_ <hug> s` \| `_ p u n` \| `_ p u n` |
| 3 | `_` and `<hug>`, 3 times | `<hug>` \| `<_hug>` \| `<_hug> s` \| `<_hug> s` \| `_ p u n` \| `_ p u n` |

In step 1, `u` and `g` are also together 4 times. When there's a tie, it doesn't matter much which goes first.

That's the 3 new tokens it was asked for, so this is the end result:

- **The tokens:** the single letters `_`, `g`, `h`, `n`, `p`, `s` and `u`, and the new ones `<hu>`, `<hug>` and `<_hug>`.
- **The text:** `<hug>` `<_hug>` `<_hug>` `s` `<_hug>` `s` `_` `p` `u` `n` `_` `p` `u` `n`

The text was 25 letters, and now it's 14 tokens. `hug` is common, so it became a single token. `hugs` is a word it knows and an ending. `pun` is rarer, so it's still in single letters, but it can be written all the same.

With more joins, the next ones would have been `<_p>`, `<un>`, `<_hugs>` and `<_pun>`. Then each word would be one token, and the text only 6. Real text has far too many different words for that, so there are always some left in pieces.

Two details:

- **The space belongs to the word after it.** So `_hug` in the middle of a sentence and `hug` at the start are different tokens. It means that the text can be put back together just by joining the tokens.
- **Tokens never go from one word into the next.** Otherwise it would waste them on things like `of_the`.

## What it learns from books

The program learns 4,096 tokens from nine books: all of Shakespeare, four novels by Charles Dickens, two by Jane Austen, and one each by Emily and Charlotte Brontë. The last tenth of each is kept back for testing.

Why 4,096? It's a choice, like the 3 above. It includes the 256 tokens for single letters, so the program makes 3,840 joins. That's enough for the common words to be single tokens, but still small enough for a small network. [How many tokens?](#how-many-tokens) compares it with other numbers.

The first pairs are what you'd expect in English. `the` takes only two steps:

```
The first pairs to be joined:
  256  " " + "t" = " t"
  257  "h" + "e" = "he"
  258  " " + "a" = " a"
  259  "i" + "n" = "in"
  260  " " + "s" = " s"
  261  " " + "w" = " w"
  262  "o" + "u" = "ou"
  263  "r" + "e" = "re"
  264  " t" + "he" = " the"
  265  "n" + "d" = "nd"
  266  " " + "m" = " m"
  267  "h" + "a" = "ha"
```

Each token has a number, which is what a network will read. They start at 256, as the numbers before that are for single letters. That's every value which fits in a byte, so any text at all can be turned into tokens.

By the end, they're mostly whole words and names, and the most useful pieces of others:

```
The last ones:
  " key" " smiling" " teeth" "TITUS" " withal" " generally" " delay" " absolute" " prepar" " Prov"
  "PORTIA" "BENEDICK" " PEDRO" "case" "erve" " dar" " hill" " press" " fors" " sear"
```

You can see what it has been reading. Other books would give other tokens.

## Using them

To turn a sentence into tokens, start with its letters, and join the same pairs in the same order:

```
  It| was| the| best| of| times|,| it| was| the| worst| of| times
  51 letters, 13 tokens: 775 333 264 1054 286 1539 44 319 333 264 3106 286 1539

  Where|fore| art| thou| Rome|o|?
  25 letters, 7 tokens: 1239 537 1053 398 1695 111 63

  My| sm|art|ph|one| needs| char|ging|.
  29 letters, 9 tokens: 752 796 427 1458 450 3907 1263 2010 46
```

The first is all whole words. The last has one which none of these writers ever saw, but it can still be written, in four pieces.

In the code, that's:

```c
tensor_bpe_t *bpe = tensor_bpe_train(pool, text, size, 4096);
tensor_t *tokens = tensor_bpe_encode(pool, bpe, "Wherefore art thou Romeo?", 25);
```

`tokens` is an int32 tensor, ready for `nn_tokens` from [names_gpt](../names_gpt/README.md). `tensor_bpe_decode` turns tokens back into text.

## In and out

A network only ever sees the numbers. So text is turned into tokens on the way in, and tokens back into text on the way out:

```
  "It was the best"                                  " of"
          |                                             ^
          v                                             |
   text to tokens                                tokens to text
          |                                             ^
          v                                             |
  775 333 264 1054  ------->  network  ------->        286

  (both sides use the same vocabulary)
```

The list of all the tokens and their numbers is called the **vocabulary**. The vocabulary, together with the joins which made it, is called a **tokenizer**.

It has to be the same one on both sides, and the same one the network was trained with. The numbers mean nothing by themselves: 286 is ` of` only because it was the 31st pair to be joined. With a different vocabulary, 286 would be something else, and the network would read and write nonsense. So the tokenizer is kept with the network: `tensor_bpe_save` writes it to a file, and `tensor_bpe_load` reads it back.

## How many tokens?

With more to choose from, the same text needs fewer. This is for the parts of the books which were kept back:

```
   512 tokens to choose from: 631998 needed, 2.1 letters each
  1024 tokens to choose from: 508825 needed, 2.6 letters each
  2048 tokens to choose from: 437673 needed, 3.0 letters each
  4096 tokens to choose from: 391682 needed, 3.3 letters each
  8192 tokens to choose from: 359752 needed, 3.6 letters each
```

Each time there are twice as many, it helps less. Going from 512 to 1,024 makes the text 19% shorter, but going from 4,096 to 8,192 only makes it 8% shorter.

More tokens also have a cost. Each one needs its own row of numbers in the network, and its own output when choosing what comes next, so twice as many tokens makes those parts twice as big. And each one needs to be found often enough in the text for the network to learn what it means.

So 4,096 is a balance for a small network and nine books. There's nothing special about the exact number: it's a power of 2 only out of habit, and 4,000 would do just as well. GPT-2 has 50,257, but it learned from thousands of times more text.

## The books

They come from [Project Gutenberg](https://www.gutenberg.org), and are old enough to be out of copyright in most of the world. [download.sh](download.sh) tidies them up:

- It removes what Project Gutenberg adds at the start and end.
- It uses plain quotes and dashes, so that there aren't several kinds of each.
- It joins the lines of the novels, which were broken to fit on a page. A network would learn to copy that. It keeps the lines of the plays, as they're part of the verse.

Project Gutenberg sometimes corrects a book, so your numbers may be slightly different.

## What limits it

- The tokens are only about spelling. `_king` and `King` are as different as any other two, until a network learns that they mean nearly the same.
- A network which reads tokens can't see the letters inside them. That's why language models sometimes make mistakes when you ask them to spell a word or count its letters.
- They suit the text they came from. Other languages, or computer programs, would be cut into many small pieces.
- Cutting up a text doesn't say anything about what comes next in it. That takes a network trained on the tokens, as in [books_gpt](../books_gpt/README.md).

The program exits with a failure if the tokens don't turn back into exactly the same text.
