# Examples

Read these in order. Each builds on the one before.

## 1. [tensors](tensors/README.md): blocks of numbers, and sums with them

```bash
make tensors
```

Adds up the sales of a fruit stall. Nothing is learned yet. It shows:

- what a tensor is, and its shape
- `add`, `sub` and `mul`, one number at a time, and using a smaller tensor for every row
- `sum` and `mean`, which leave one number
- `slice` and `reshape`, which see the same numbers in another way
- what a gradient is, with prices in place of weights

## 2. [matmul](matmul/README.md): multiplying matrices

```bash
make matmul
```

Works out what a stall earns with two lists of prices. This is most of the work in a network. It shows:

- `matmul`: each row of one matrix with each column of the other
- a layer, which multiplies by weights and adds a bias
- `transpose`, and `matmul_t` for when the second matrix is on its side
- which shapes fit, and why it's slow

## 3. [line](line/README.md): learning from measurements

```bash
make line
```

Learns the line that's closest to some points, with one weight and one bias. It shows:

- what a weight and a bias do, and what goes wrong without a bias
- the loss, `mse`: how far off the answers are
- gradients, which say which way to change each of them
- the learning rate, and what happens when it's too large

## 4. [activations](activations/README.md): making a line bend

```bash
make activations
```

Shows what goes between the layers of a network: `sigmoid`, `tanh`, `relu`, `gelu` and `silu`. It shows:

- what each of them does to a number, and its slope
- two straight lines joined by `relu`, to make one which bends
- why a network can't learn where the curve is flat

## 5. [norm](norm/README.md): keeping numbers at a sensible size

```bash
make norm
```

Puts the same temperatures on two scales, and then makes them the same again. It shows:

- `layernorm`, which shifts and scales each row of numbers
- `rmsnorm`, which only scales it, and is less work
- what happens to the numbers in a network with 20 layers, with and without them

## 6. [reference](reference/README.md): every operation and layer, beside PyTorch and Keras

There's no program for this one. It's for looking things up, and has:

- every operation and every layer in the library, with a link to the example which explains it
- what to write for the same thing in PyTorch, and in Keras with TensorFlow
- the same network written with all three
- what's different, when two functions with the same name give different numbers

## 7. [xor](xor/README.md): a network written out by hand

```bash
make xor
```

A two-layer network learns XOR, the simplest problem one layer can't solve. Every weight, bias and operation is written out by hand, so you can see:

- what a network is: `matmul`, `add` and an activation, twice
- how the loss is built from `sub`, `mul` and `mean`
- one training step: forward, `tensor_backward`, then `tensor_sgd`
- how gradients pass back through each operation (the README has a table)

## 8. [xor_nn](xor_nn/README.md): the same network, built from layers

```bash
make xor_nn
```

The same network and problem, using the layer API in `tensor/nn.h`. It shows:

- a network as a list of layers: `nn_linear`, `nn_tanh`, `nn_sigmoid`
- the network keeping its own parameters, so `nn_sgd` updates them all
- `tensor_mse` as one loss operation in place of three

## 9. [softmax](softmax/README.md): turning scores into chances

```bash
make softmax
```

Turns a score for each kind of weather into the chance of it. It shows:

- `softmax`, which makes chances out of any scores, and `argmax`, which finds the highest
- `sample`, which picks one by its chance, and the temperature
- `cross_entropy`, the loss when the answer is one of several kinds
- chances learned from ten days of weather

## 10. [iris](iris/README.md): classifying real data

```bash
make iris
```

Tells three species of iris apart from four measurements, using 150 real flowers. It shows:

- classification: the network outputs logits, one score per species
- cross-entropy loss, softmax probabilities, and int32 labels
- standardising the inputs before training
- a training set and a test set, and accuracy on each
- overfitting: test accuracy peaking and then dropping while training accuracy keeps rising

## 11. [mnist](mnist/README.md): recognising handwritten digits

```bash
make mnist
```

Recognises digits from 28×28 pixel images, using 60,000 of them for training. It downloads the images (11 MB) the first time. It shows:

- loading a dataset from files
- training on small batches, shuffled before every pass ("epoch")
- views: `tensor_slice` and `tensor_reshape` make a batch without copying it
- how much the loop order matters in matrix multiplication

## 12. [optimisers](optimisers/README.md): SGD, momentum and Adam

```bash
make optimisers
```

Trains three copies of a network on the same digits, each with a different way of updating the weights. It shows:

- momentum: stepping along an average of recent gradients
- Adam: a step size of its own for every weight
- vanishing gradients: why stacked sigmoid layers are slow to train
- how much the learning rate matters, and that Adam isn't always better

## 13. [overfitting](overfitting/README.md): weight decay and dropout

```bash
make overfitting
```

Trains on 1,000 digits, 200 of them with the wrong label, and watches a network memorise the mistakes. It shows:

- overfitting: 100% on the training set, and getting worse on new digits
- weight decay: pulling weights towards zero
- dropout: switching off random units, only while training
- choosing settings with a validation set, not the test set

## 14. [filters](filters/README.md): finding edges in a picture

```bash
make filters
```

Slides small filters over a picture of a 4. Nothing is trained until the end. It shows:

- `conv2d`, which uses the same few weights at every pixel
- `unfold`, which cuts out the patch around each pixel
- `maxpool2d`, which makes the result smaller
- a filter which is learned, and turns out the same as the one written by hand

## 15. [conv](conv/README.md): convolutional networks

```bash
make conv
```

Trains a convolutional network and a dense one on the same digits, then tests both with the digits moved a few pixels. It takes about a minute. It shows:

- filters: a small set of weights used at every position in the image
- max pooling, to shrink the image between layers
- `conv2d` as a matrix multiply, after copying out the patch of image at each position
- better accuracy with far fewer parameters

## 16. [digits](digits/README.md): train once, use it later

```bash
make digits
```

One program trains a network and saves it. Another loads it and recognises digits straight away. It shows:

- saving and loading a whole network with `nn_save` and `nn_load`
- what's in a GGUF file, the format llama.cpp uses
- using a network without any training code

## 17. [names](names/README.md): making up names, a character at a time

```bash
make names
```

Learns from 7,200 real names, then makes up new ones. It's the first step towards a language model. It shows:

- predicting the next character, and feeding it back in
- embeddings: a row of trainable numbers for each character
- sampling from the probabilities, with a temperature
- a loss which can't reach zero, and what to compare it with

## 18. [names_rnn](names_rnn/README.md): a network with a memory

```bash
make names_rnn
```

Learns from the same names with a recurrent network (RNN), which reads one character at a time. It shows:

- a memory, passed from each step to the next
- the same weights used at every step, and how ordinary backpropagation trains them
- batches of names with different lengths, using padding
- vanishing gradients again: why it's hard to learn to remember

## 19. [names_gru](names_gru/README.md): choosing what to remember

```bash
make names_gru
```

Trains a gated recurrent unit (GRU) on the same names, next to the RNN. It shows:

- gates: numbers between 0 and 1 which decide what to keep in the memory
- more of the gradient getting back to the early letters
- recurrent networks built from layers, with `nn_rnn`, `nn_gru` and `nn_forward_step`
- comparing networks fairly: as many weights in each, and more than one run

## 20. [names_attention](names_attention/README.md): a tiny transformer

```bash
make names_attention
```

Learns from the same names with attention, in a network with the same design as GPT. It shows:

- queries, keys and values, and which letters the trained network looks at
- a mask, so that it can't see the answers
- embeddings for positions, residual connections and layer normalisation
- a learning rate which falls during training
- why it's only a draw with the GRU on short names

## 21. [names_gpt](names_gpt/README.md): a small GPT, built from layers

```bash
make names_gpt
```

The same network as `names_attention`, using the layer API. It shows:

- a GPT as a list of layers: `nn_tokens`, `nn_transformer`, `nn_layernorm` and `nn_linear`
- writing text with `nn_generate`
- prompts: finishing a name from its first few letters

## 22. [metal](metal/README.md): using the GPU of a Mac

```bash
make CTENSOR_METAL=ON metal
```

Times the CPU against the GPU, for multiplying matrices and for training GPTs of different sizes. Then it moves one operation at a time to the GPU. It needs a Mac with Apple silicon. It shows:

- why bigger networks need a GPU, and why the names didn't
- a kernel: a function which thousands of threads run at once
- why copying small tiles into fast memory matters so much
- when the CPU is quicker, and why the work which isn't sped up soon matters most

## 23. [tokens](tokens/README.md): from letters to pieces of words

```bash
make tokens
```

Learns how to cut text into tokens, from the books of Shakespeare, Dickens, Austen and the Brontës. It downloads them the first time. There's no network in this one. It shows:

- why neither letters nor whole words are right for real text
- byte-pair encoding: joining the pair found together most often, again and again
- which tokens it finds, and how it copes with a word it has never seen
- how many tokens to have

## 24. [books_gpt](books_gpt/README.md): writing like the books

```bash
make CTENSOR_METAL=ON books_gpt
```

Trains a GPT on the tokens from those books, with the GPU, and then writes with it. The training takes about 10 minutes, but only the first time. It shows:

- how a long text becomes training examples
- perplexity: how unsure the network is
- what helps when training a larger network: a learning rate which climbs and then falls, and a limit on the size of the gradients
- how the prompt decides the style, from a play to a novel

## 25. [turns](turns/README.md): a conversation with a character

```bash
make CTENSOR_METAL=ON turns
```

You and the network trained on books take turns to speak, as Romeo and Juliet, or any characters you like. There's no new training. It shows:

- what a prompt is, and how a conversation becomes one
- why the network has to be stopped at the end of its turn
- that the script is its only memory, and what happens when it gets too long
- how chatbots do the same

## 26. [faster_writing](faster_writing/README.md): remembering what's been read

```bash
make CTENSOR_METAL=ON faster_writing
```

Writes the same text twice with the network trained on books, and compares the time and memory. It shows:

- why reading everything again for each new token is a waste
- which parts of attention can be remembered: the keys and values, known as a KV cache
- what that costs in memory
- why gradients are only needed for training

## 27. [lazy](lazy/README.md): running operations later

```bash
make CTENSOR_METAL=ON lazy
```

Puts the operations in a list instead of running them straight away, and plans the memory before running it. Then it sends the list to the GPU in one go. It trains the same GPT in four ways. It shows:

- why a step of training needs so much memory
- how long each result is needed, and how they can share the same place
- why training needs more memory than only using a network
- why a GPU spends so much time waiting, and how to avoid it
- what you give up: most results can't be read afterwards

## 28. [quantisation](quantisation/README.md): storing a network in fewer bits

```bash
make CTENSOR_METAL=ON quantisation
```

Stores the network trained on books in 16, 8 and 4 bits for each weight, and compares the size, the test loss, the speed and the writing. It shows:

- how a block of numbers is packed into 4 bits each
- what losing precision means in practice, and why the network still works
- what the names of downloaded models mean, such as `Q4_K_M`
- why small processors need this, and what more they need without an FPU

## 29. [gpt2](gpt2/README.md): using weights someone else trained

```bash
make CTENSOR_METAL=ON gpt2
```

Writes text with GPT-2, a network with 124 million parameters which OpenAI trained and published. It downloads the network (330 MB) the first time. It shows:

- how the same layers become a much larger network
- what GPT-2 does differently: GELU, biases, and one table used at both ends
- what it takes to read someone else's file: names, rows and columns, and the tokenizer
- what a network learns from millions of web pages
- how packing it into 8 bits takes a quarter of the memory, and why one table can't have 4
- how to check that it's calculated correctly

## 30. [sampling](sampling/README.md): choosing the next word

```bash
make CTENSOR_METAL=ON sampling
```

Writes with GPT-2 again, and only changes how each token is picked. Nothing is trained, and the measurements take a few minutes. It shows:

- why always taking the likeliest token goes round in circles
- what `temperature`, `top_k` and `top_p` do, the settings found in most programs for language models
- that people write words which are hard to guess
- why facts need a different setting from stories

## 31. [finetune](finetune/README.md): training GPT-2 some more

```bash
make CTENSOR_METAL=ON finetune
```

Starts from GPT-2's weights, and trains them some more: on the books, on facts, and to say "I don't know". The first time, it trains for about half an hour. It shows:

- how much of a head start someone else's weights are
- how LoRA trains a four-hundredth of the numbers, and saves 1.2 MB instead of a whole network
- what hallucinations are, and why they happen
- why teaching it the right answers isn't enough, and what training it to say "I don't know" looks like

## 32. [instruct](instruct/README.md): teaching GPT-2 to answer

```bash
make CTENSOR_METAL=ON instruct
```

Trains GPT-2 on questions which people have answered, then asks it some others. The first time, it downloads GPT-2 and the questions, and trains for a few minutes. It shows:

- why GPT-2 doesn't answer questions, and what instruction tuning changes
- how to learn only from the answers, and how it learns to stop
- that it can know something without being able to say it
- how a network finds the easiest rule in its data, which can be the wrong one

## 33. [preference](preference/README.md): showing it which answer is better

```bash
make CTENSOR_METAL=ON preference
```

Trains the network from `instruct` on pairs of answers, so that it says when it doesn't know a capital. It takes about four minutes, once that network is there. It shows:

- why some things can't be taught with good answers alone
- direct preference optimisation (DPO), and its loss
- why a loss which falls doesn't mean that the answers got better
- how to test fairly with few questions, by keeping different ones apart in turn

## 34. [search](search/README.md): finding text by what it means

```bash
make CTENSOR_METAL=ON search
```

Finds the paragraph of Wikipedia which answers a question, then has the network from `instruct` read it and answer. The first time, it downloads 35 MB and trains for about 12 minutes, once that network is there. It shows:

- how to search by words, with an index, and what that can't find
- how to turn a whole text into one row of numbers, so that similar meanings have similar rows
- how to train that with only pairs which belong together
- how much better the answers are with the facts to read, and what happens when they're the wrong ones

## 35. [grammar](grammar/README.md): an answer in exactly the right form

```bash
make CTENSOR_METAL=ON grammar
```

Gives the network from `instruct` rules for how to write its answer, such as yes or no, one from a list, or JSON. Nothing is trained, once that network is there. It shows:

- how to write the rules down, and rule out the tokens which break them
- why the form is always right, but the answer may not be
- how the form changes what a network gets right
- why picking one token at a time can lead to the wrong answer

## 36. [tools](tools/README.md): letting it ask for help

```bash
make CTENSOR_METAL=ON tools
```

Teaches the network from `instruct` to ask for a sum to be worked out, or for a fact about a country to be looked up, and to answer with the result. It trains for about 8 minutes the first time, once that network is there. It shows:

- how a network which only writes text can use a program
- how to make the questions to train on with a program, and what to leave out of the loss
- why the questions have to be asked in many ways
- what a grammar fixes in a call, and what it can't

## 37. [rotate](rotate/README.md): where each word is

```bash
make rotate
```

Puts the same word in six places, and tells them apart by turning its numbers. It shows:

- `turns` and `rotate`, which turn pairs of numbers by an angle for each position
- scores which only depend on how far apart two words are
- why some of the pairs turn quickly, and others slowly

## 38. [evaluation](evaluation/README.md): how good is a network?

```bash
make CTENSOR_METAL=ON evaluation
```

Asks GPT-2, after the training in `instruct`, and SmolLM2 the same questions. They're nearly the same size, but SmolLM2 is five years newer. It downloads 270 MB the first time, and trains nothing, once the network from `instruct` is there. It shows:

- what has changed since GPT-2, in the training and in the layers
- how much better the answers are, on the tests from the other examples
- what still goes wrong, and why a grammar and the other ways to help still matter
- why better networks need so much memory, and what a mixture of experts is
