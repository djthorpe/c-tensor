# Taking turns

The [last example](../books_gpt/README.md) wrote text by itself. In this one you have a conversation with it, using the same network, with no more training.

That's possible because the network has read all of Shakespeare, and a play is people taking turns to speak.

```bash
make CTENSOR_METAL=ON turns
```

If you haven't trained the network yet, this does it first, which takes about 10 minutes. You are Romeo, and the network is Juliet. To choose other characters:

```bash
make CTENSOR_METAL=ON turns YOU=macbeth THEM="lady macbeth"
```

Inference, with the network trained on books:

```
ROMEO: Good morrow, my love.
JULIET: What is there?
  (read 15 tokens)

ROMEO: Who is that at the door?
JULIET: Now, good sir.
  (read 36 tokens)

ROMEO: Will you marry me?
JULIET: No, no, my lord.
  (read 56 tokens)

ROMEO: What will your father say?
JULIET: Ay, I will be upon the untun's death.
  (read 79 tokens)

ROMEO: Then let us go to the church.
JULIET: [Aside.] And how did you tear the king?
  (read 79 tokens, and has forgotten the first 3 turns)
```

Your replies will be different if your network is, or if you say something else.

## It's only carrying on a script

The network can do one thing: carry on from some text. It doesn't know what a question is, or that someone is talking to it.

So the program keeps the conversation as a script, laid out like the plays. A **turn** is one person's name and what they say. After your second line, this is the script:

```
ROMEO.
Good morrow, my love.

JULIET.
What is there?

ROMEO.
Who is that at the door?

JULIET.
```

It stops just after Juliet's name. In the plays, what comes next is always something that Juliet says, so that's what the network writes. This is the **prompt**: the text which the network is given to carry on from.

```mermaid
flowchart LR
    a["you type<br/>a line"] --> b["add it to<br/>the script"] --> c["add the other<br/>name"] --> d["network<br/>carries on"] --> e["stop at the<br/>end of the turn"]
    e -->|"add the reply to the script"| a
```

## Knowing when to stop

The network doesn't know that it's only playing Juliet. Left alone, it would finish her line, then write Romeo's next line for you, and then carry on with both of them.

So the program has to stop it. In the plays there's a blank line after every turn, and the network has learned to write one too. The program looks at each token as it's written, and when there's a blank line, it's your turn again.

In [names_gpt](../names_gpt/README.md#finishing-a-name) the network stopped by choosing an end token. This is the same idea, but with a blank line as the sign.

## The script is its only memory

The network doesn't remember anything between turns. Its parameters don't change as you talk. It only seems to follow the conversation because it's given the whole script again, every time. That's why the number of tokens it reads keeps growing.

It can only read 128 tokens at once, and some of that has to be kept free for the reply. When the script gets too long, the program leaves out the oldest turns, and as far as the network knows, they never happened. In the conversation above, by the fifth line it has forgotten the first three turns.

When you finish, the program prints the last prompt, so that you can see exactly what the network knew.

## How chatbots do it

A chatbot works in the same way. Each time you send a message, the model reads the conversation so far, and carries on from it. The main differences are:

- **Marking the turns.** Names and blank lines aren't reliable, as they could be part of what someone says. So there are special tokens, which can't be typed, for where each turn starts and ends, and whose it is. The model ends its turn by writing one, as with the end token for names.
- **A longer memory.** They can read many thousands of tokens at once, but there's still a limit. What fits is called the **context window**. Here it's 128 tokens.
- **More training.** They've been trained on many examples of good conversations, so they have learned to answer.

## What limits it

- **It doesn't really answer you.** The replies sound like Shakespeare, and are about the right length, but they're only what might come next in a play. Answering questions would need more training, on conversations.
- **It doesn't stay in character.** There are only 125 speeches by Juliet, out of more than 31,000. Her name tells the network to write a speech, but not much about who she is.
- **It forgets quickly**, as it can only read 128 tokens.

Giving it the whole script each time sounds slow, but most of it hasn't changed since the last turn. The next example, [faster_writing](../faster_writing/README.md), shows how it avoids reading that part again.
