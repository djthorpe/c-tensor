BUILD_DIR := build
BUILD_TYPE ?= RelWithDebInfo
MNIST_DIR := examples/mnist/data
CMAKE := $(shell which cmake)

.PHONY: all config build test xor xor_nn iris mnist mnist-data optimisers overfitting conv clean

all: build

config:
	@test -x "$(CMAKE)" || (echo "Missing cmake binary" && exit 1)
	@$(CMAKE) -B $(BUILD_DIR) -D CMAKE_BUILD_TYPE=$(BUILD_TYPE)

build: config
	@$(CMAKE) --build $(BUILD_DIR)

test: build
	@cd $(BUILD_DIR) && ctest --output-on-failure

xor: build
	@$(BUILD_DIR)/xor

xor_nn: build
	@$(BUILD_DIR)/xor_nn

iris: build
	@$(BUILD_DIR)/iris

mnist: build mnist-data
	@$(BUILD_DIR)/mnist $(MNIST_DIR)

optimisers: build mnist-data
	@$(BUILD_DIR)/optimisers $(MNIST_DIR)

overfitting: build mnist-data
	@$(BUILD_DIR)/overfitting $(MNIST_DIR)

conv: build mnist-data
	@$(BUILD_DIR)/conv $(MNIST_DIR)

mnist-data:
	@examples/mnist/download.sh $(MNIST_DIR)

clean:
	@rm -rf $(BUILD_DIR)
