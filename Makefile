BUILD_DIR := build
CMAKE := $(shell which cmake)

.PHONY: all config build test xor xor_nn iris clean

all: build

config:
	@test -x "$(CMAKE)" || (echo "Missing cmake binary" && exit 1)
	@$(CMAKE) -B $(BUILD_DIR) -D CMAKE_BUILD_TYPE=Debug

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

clean:
	@rm -rf $(BUILD_DIR)
