BUILD_DIR := build
BUILD_TYPE ?= RelWithDebInfo
MNIST_DIR := examples/mnist/data
BOOKS_DIR := examples/tokens/data
GPT2_DIR := examples/gpt2/data
FACTS_DIR := examples/finetune/data
SEARCH_DIR := examples/search/data
INSTRUCT_DIR := examples/instruct/data
EVALUATION_DIR := examples/evaluation/data
DIGITS_MODEL := $(BUILD_DIR)/digits.gguf
BOOKS_MODEL := $(BUILD_DIR)/books.gguf
BOOKS_TOKENS := $(BUILD_DIR)/books_tokens.gguf
CMAKE := $(shell which cmake)

# Set to ON to use the GPU of a Mac: make CTENSOR_METAL=ON test
CTENSOR_METAL ?= OFF

# Where make install puts the library
PREFIX ?= /usr/local

.PHONY: all config build install test wasm wasm_config wasm_install wasm_test web tensors matmul line activations xor xor_nn softmax iris mnist mnist-data optimisers overfitting filters conv digits digits_train names names_rnn names_gru norm names_attention names_gpt metal tokens books books_gpt books_gpt_train books_model turns faster_writing lazy quantisation gpt2 gpt2-data finetune finetune_books finetune_lora finetune_facts finetune_unsure finetune-data instruct instruct_train instruct-data preference sampling search search_models search_test search_train search-data grammar grammar_models grammar_test tools tools_models tools_train tools_test rotate evaluation evaluation_models evaluation_test evaluation-data clean

all: build

config:
	@test -x "$(CMAKE)" || (echo "Missing cmake binary" && exit 1)
	@$(CMAKE) -B $(BUILD_DIR) -D CMAKE_BUILD_TYPE=$(BUILD_TYPE) -D CTENSOR_METAL=$(CTENSOR_METAL)

build: config
	@$(CMAKE) --build $(BUILD_DIR)

# Only builds the library, and not the tests and examples
install: config
	@$(CMAKE) --build $(BUILD_DIR) --target tensor
	@$(CMAKE) --install $(BUILD_DIR) --prefix "$(abspath $(PREFIX))"

test: build
	@cd $(BUILD_DIR) && ctest --output-on-failure

# The same for WebAssembly, with Emscripten. It's installed next to the library for this
# computer, with the same headers.
WASM_DIR := $(BUILD_DIR)/wasm
wasm_config:
	@command -v emcmake >/dev/null || (echo "Missing emcmake: install Emscripten first" && exit 1)
	@emcmake $(CMAKE) -B $(WASM_DIR) -D CMAKE_BUILD_TYPE=$(BUILD_TYPE) -D CMAKE_INSTALL_LIBDIR=lib/wasm32-emscripten

wasm: wasm_config
	@$(CMAKE) --build $(WASM_DIR) --target tensor tensor_js

wasm_install: wasm
	@$(CMAKE) --install $(WASM_DIR) --prefix "$(abspath $(PREFIX))"

# Runs the tests in Node
wasm_test: wasm_config
	@$(CMAKE) --build $(WASM_DIR)
	@cd $(WASM_DIR) && ctest --output-on-failure

# The examples which have a page for a web browser, with the library next to them
WEB_DIR := $(BUILD_DIR)/web
web: wasm
	@mkdir -p $(WEB_DIR) && cp $(WASM_DIR)/tensor.js src/web/* $(WEB_DIR)
	@for page in examples/*/index.html; do \
		dir=$$(dirname $$page); web=$(WEB_DIR)/$$(basename $$dir); \
		mkdir -p $$web && cp $$dir/*.html $$dir/*.js $$web && echo "Open $$web/index.html" || exit 1; \
	done

# An example in Node, with the library compiled for WebAssembly: make xor_node
%_node: web
	@node examples/$*/main.js $(WEB_DIR)/tensor.js

tensors: build
	@$(BUILD_DIR)/tensors

matmul: build
	@$(BUILD_DIR)/matmul

line: build
	@$(BUILD_DIR)/line

activations: build
	@$(BUILD_DIR)/activations

norm: build
	@$(BUILD_DIR)/norm

xor: build
	@$(BUILD_DIR)/xor

xor_nn: build
	@$(BUILD_DIR)/xor_nn

softmax: build
	@$(BUILD_DIR)/softmax

iris: build
	@$(BUILD_DIR)/iris

mnist: build mnist-data
	@$(BUILD_DIR)/mnist $(MNIST_DIR)

optimisers: build mnist-data
	@$(BUILD_DIR)/optimisers $(MNIST_DIR)

overfitting: build mnist-data
	@$(BUILD_DIR)/overfitting $(MNIST_DIR)

filters: build
	@$(BUILD_DIR)/filters

conv: build mnist-data
	@$(BUILD_DIR)/conv $(MNIST_DIR)

# Uses the saved network, training one first if there isn't one
digits: build mnist-data $(DIGITS_MODEL)
	@$(BUILD_DIR)/digits $(MNIST_DIR) $(DIGITS_MODEL)

digits_train: build mnist-data
	@$(BUILD_DIR)/digits_train $(MNIST_DIR) $(DIGITS_MODEL)

$(DIGITS_MODEL): | build mnist-data
	@$(BUILD_DIR)/digits_train $(MNIST_DIR) $(DIGITS_MODEL)

names: build
	@$(BUILD_DIR)/names examples/names/names.txt

names_rnn: build
	@$(BUILD_DIR)/names_rnn examples/names/names.txt

names_gru: build
	@$(BUILD_DIR)/names_gru examples/names/names.txt

names_attention: build
	@$(BUILD_DIR)/names_attention examples/names/names.txt

names_gpt: build
	@$(BUILD_DIR)/names_gpt examples/names/names.txt

# Needs CTENSOR_METAL=ON
metal: build
	@$(BUILD_DIR)/metal

tokens: build books
	@$(BUILD_DIR)/tokens $(BOOKS_DIR)/*.txt

# Uses the saved network, training one first if there isn't one. To choose how the
# text starts: make books_gpt PROMPT="Once upon a time". The shell looks up PROMPT,
# rather than make, so that it can have quotes in it.
books_gpt: books_model
	@$(BUILD_DIR)/books_gpt $(BOOKS_MODEL) $(BOOKS_TOKENS) $${PROMPT:+"$$PROMPT"}

books_gpt_train: build books
	@$(BUILD_DIR)/books_gpt_train $(BOOKS_MODEL) $(BOOKS_TOKENS) $(BOOKS_DIR)/*.txt

# A conversation with the network trained by books_gpt. To choose the characters:
# make turns YOU=macbeth THEM="lady macbeth"
YOU ?= romeo
THEM ?= juliet
turns: books_model
	@$(BUILD_DIR)/turns $(BOOKS_MODEL) $(BOOKS_TOKENS) "$(YOU)" "$(THEM)"

faster_writing: books_model
	@$(BUILD_DIR)/faster_writing $(BOOKS_MODEL) $(BOOKS_TOKENS)

lazy: build
	@$(BUILD_DIR)/lazy

# Saves the packed networks next to the original. The books are to test them.
quantisation: books_model books
	@$(BUILD_DIR)/quantisation $(BOOKS_MODEL) $(BOOKS_TOKENS) $(BUILD_DIR) $(BOOKS_DIR)/*.txt

# Downloads the network the first time (330 MB). To choose how the text starts:
# make gpt2 PROMPT="Once upon a time", or BITS=8 to use less memory
gpt2: build gpt2-data
	@$(BUILD_DIR)/gpt2 $(if $(BITS),-b $(BITS)) $(GPT2_DIR)/gpt2.f16.gguf $${PROMPT:+"$$PROMPT"}

# Writes with GPT-2, picking the next token in several ways, and compares them. To only
# write, from a prompt of your own: make sampling PROMPT="The sea is"
sampling: build gpt2-data finetune-data
	@$(BUILD_DIR)/sampling $${PROMPT:+-p "$$PROMPT"} $(GPT2_DIR)/gpt2.f16.gguf $(FACTS_DIR)/countryInfo.txt $(FACTS_DIR)/*.xml

# Writes with GPT-2, and with it after some more training. It's trained first if there
# isn't a saved network. The training is on books, or with make finetune TRAINED=lora,
# one of the others below.
TRAINED ?= books
finetune: build gpt2-data
	@test -f $(BUILD_DIR)/gpt2_$(TRAINED).gguf || $(MAKE) --no-print-directory finetune_$(TRAINED)
	@$(BUILD_DIR)/finetune $(if $(filter lora,$(TRAINED)),-l) $(GPT2_DIR)/gpt2.f16.gguf $(BUILD_DIR)/gpt2_$(TRAINED).gguf $${PROMPT:+"$$PROMPT"}

finetune_books finetune_lora: finetune_%: build gpt2-data books
	@$(BUILD_DIR)/finetune_train $* $(GPT2_DIR)/gpt2.f16.gguf $(BUILD_DIR)/gpt2_$*.gguf $(BOOKS_DIR)/*.txt

finetune_facts finetune_unsure: finetune_%: build gpt2-data finetune-data
	@$(BUILD_DIR)/finetune_train $* $(GPT2_DIR)/gpt2.f16.gguf $(BUILD_DIR)/gpt2_$*.gguf $(FACTS_DIR)/countryInfo.txt $(FACTS_DIR)/*.xml

# Asks GPT-2 some questions, and asks it again after training it to answer them. It's
# trained first if there isn't a saved network. To choose the question:
# make instruct PROMPT="What is the capital of Japan?", or add LORA=1 to train with LoRA
# To pick each token at random, in place of the likeliest, add SAMPLE=1
INSTRUCT_MODEL := $(BUILD_DIR)/gpt2_instruct$(if $(LORA),_lora).gguf
instruct: build gpt2-data
	@test -f $(INSTRUCT_MODEL) || $(MAKE) --no-print-directory instruct_train
	@$(BUILD_DIR)/instruct $(if $(LORA),-l) $(if $(SAMPLE),-p) $(GPT2_DIR)/gpt2.f16.gguf $(INSTRUCT_MODEL) $${PROMPT:+"$$PROMPT"}

instruct_train: build gpt2-data instruct-data finetune-data
	@$(BUILD_DIR)/instruct_train $(if $(LORA),lora,all) $(GPT2_DIR)/gpt2.f16.gguf $(INSTRUCT_MODEL) $(INSTRUCT_DIR)/databricks-dolly-15k.jsonl $(FACTS_DIR)/countryInfo.txt

# Shows the network from make instruct which of two answers is better, then asks it again.
# To leave out a part of the training: make preference HOW=dpo, or HOW=answers
HOW ?= both
preference: build gpt2-data instruct-data finetune-data
	@test -f $(BUILD_DIR)/gpt2_instruct.gguf || $(MAKE) --no-print-directory instruct_train LORA=
	@$(BUILD_DIR)/preference $(HOW) $(GPT2_DIR)/gpt2.f16.gguf $(BUILD_DIR)/gpt2_instruct.gguf $(INSTRUCT_DIR)/databricks-dolly-15k.jsonl $(FACTS_DIR)/countryInfo.txt

# Finds the paragraph which answers a question, then asks the network from make instruct
# with that to read. GPT-2 is trained to search first, if there isn't a saved file. To ask
# something else: make search PROMPT="What did Tesla build?"
SEARCH_MODEL := $(BUILD_DIR)/gpt2_search.gguf
SEARCH_ARGS := $(GPT2_DIR)/gpt2.f16.gguf $(SEARCH_MODEL) $(BUILD_DIR)/gpt2_instruct.gguf $(SEARCH_DIR)/dev-v1.1.json
search_models: build gpt2-data search-data
	@test -f $(BUILD_DIR)/gpt2_instruct.gguf || $(MAKE) --no-print-directory instruct_train LORA=
	@test -f $(SEARCH_MODEL) || $(MAKE) --no-print-directory search_train

search: search_models
	@$(BUILD_DIR)/search $(SEARCH_ARGS) $${PROMPT:+"$$PROMPT"}

# Measures how often the right paragraph is found, and how often the answer is right
search_test: search_models
	@$(BUILD_DIR)/search -t $(SEARCH_ARGS)

search_train: build gpt2-data search-data
	@$(BUILD_DIR)/search_train $(GPT2_DIR)/gpt2.f16.gguf $(SEARCH_MODEL) $(SEARCH_DIR)/train-v1.1.json $(SEARCH_DIR)/dev-v1.1.json

# Asks the network from make instruct some questions, with rules for how to answer. To use
# others: make grammar PROMPT="Is water wet?" RULES=examples/grammar/yes_no.gbnf
RULES ?= examples/grammar/json.gbnf
GRAMMAR_ARGS := $(GPT2_DIR)/gpt2.f16.gguf $(BUILD_DIR)/gpt2_instruct.gguf $(FACTS_DIR)/countryInfo.txt
grammar_models: build gpt2-data finetune-data
	@test -f $(BUILD_DIR)/gpt2_instruct.gguf || $(MAKE) --no-print-directory instruct_train LORA=

grammar: grammar_models
	@$(BUILD_DIR)/grammar $${PROMPT:+-r "$(RULES)"} $(GRAMMAR_ARGS) $${PROMPT:+"$$PROMPT"}

# Measures how often the answers are right, with and without the rules
grammar_test: grammar_models
	@$(BUILD_DIR)/grammar -t $(GRAMMAR_ARGS)

# Asks the network some questions, and runs the tools which it asks for. It's trained to ask
# for them first, if there isn't a saved network. To ask something else:
# make tools PROMPT="What is 12 times 12?"
# With FEW=1, it's trained on only four wordings of each question.
TOOLS_MODEL := $(BUILD_DIR)/gpt2_tools$(if $(FEW),_few).gguf
TOOLS_ARGS := $(GPT2_DIR)/gpt2.f16.gguf $(TOOLS_MODEL) $(INSTRUCT_DIR)/databricks-dolly-15k.jsonl $(FACTS_DIR)/countryInfo.txt
tools_models: build gpt2-data instruct-data finetune-data
	@test -f $(TOOLS_MODEL) || $(MAKE) --no-print-directory tools_train

tools: tools_models
	@$(BUILD_DIR)/tools $(TOOLS_ARGS) $${PROMPT:+"$$PROMPT"}

tools_train: build gpt2-data instruct-data finetune-data
	@test -f $(BUILD_DIR)/gpt2_instruct.gguf || $(MAKE) --no-print-directory instruct_train LORA=
	@$(BUILD_DIR)/tools_train $(if $(FEW),few) $(GPT2_DIR)/gpt2.f16.gguf $(BUILD_DIR)/gpt2_instruct.gguf $(TOOLS_MODEL) $(INSTRUCT_DIR)/databricks-dolly-15k.jsonl $(FACTS_DIR)/countryInfo.txt

# Measures how often it asks for the right tool, and how often the answer is right, with
# rules for the calls and then without
tools_test: tools_models
	@$(BUILD_DIR)/tools -t $(TOOLS_ARGS)
	@$(BUILD_DIR)/tools -t -n $(TOOLS_ARGS)

rotate: build
	@$(BUILD_DIR)/rotate

# Asks the network from make instruct and SmolLM2 the same questions. To ask something else:
# make evaluation PROMPT="Why do cats purr?"
EVALUATION_ARGS := $(GPT2_DIR)/gpt2.f16.gguf $(BUILD_DIR)/gpt2_instruct.gguf $(EVALUATION_DIR)/SmolLM2-135M-Instruct-f16.gguf $(FACTS_DIR)/countryInfo.txt $(SEARCH_DIR)/dev-v1.1.json
evaluation_models: build gpt2-data finetune-data search-data evaluation-data
	@test -f $(BUILD_DIR)/gpt2_instruct.gguf || $(MAKE) --no-print-directory instruct_train LORA=

evaluation: evaluation_models
	@$(BUILD_DIR)/evaluation $(EVALUATION_ARGS) $${PROMPT:+"$$PROMPT"}

# Measures how many answers each of them gets right
evaluation_test: evaluation_models
	@$(BUILD_DIR)/evaluation -t $(EVALUATION_ARGS)

# The network and its tokenizer are only useful together, so train if either is
# missing. Only training needs the books.
books_model: build
	@test -f $(BOOKS_MODEL) -a -f $(BOOKS_TOKENS) || $(MAKE) --no-print-directory books_gpt_train

mnist-data:
	@examples/mnist/download.sh $(MNIST_DIR)

books:
	@examples/tokens/download.sh $(BOOKS_DIR)

gpt2-data:
	@examples/gpt2/download.sh $(GPT2_DIR)

finetune-data:
	@examples/finetune/download.sh $(FACTS_DIR)

instruct-data:
	@examples/instruct/download.sh $(INSTRUCT_DIR)

search-data:
	@examples/search/download.sh $(SEARCH_DIR)

evaluation-data:
	@examples/evaluation/download.sh $(EVALUATION_DIR)

clean:
	@rm -rf $(BUILD_DIR)
