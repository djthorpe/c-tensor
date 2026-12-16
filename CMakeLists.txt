cmake_minimum_required(VERSION 3.20)
project(tensor VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(-Wall -Wextra)
endif()

# Optimise by default: unoptimised, the mnist example is many times slower.
# CMake's own flags for this build type also define NDEBUG, which would remove
# the library's asserts and error messages, so they're replaced.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    set(CMAKE_C_FLAGS_RELWITHDEBINFO "-O3 -g")
endif()

# Library
add_library(tensor STATIC
    src/base/debug.c
    src/base/pool.c
    src/cpu/kernels.c
    src/gguf/gguf.c
    src/math/rand.c
    src/nn/nn.c
    src/tensor/autograd.c
    src/tensor/ops.c
    src/tensor/tensor.c
)
target_include_directories(tensor
    PUBLIC ${CMAKE_CURRENT_LIST_DIR}/include
    PRIVATE ${CMAKE_CURRENT_LIST_DIR}/src
)
find_library(MATH_LIBRARY m)
if(MATH_LIBRARY)
    target_link_libraries(tensor PUBLIC ${MATH_LIBRARY})
endif()

# Tests
enable_testing()
add_executable(gradcheck tests/gradcheck.c)
target_link_libraries(gradcheck tensor)
add_test(NAME gradcheck COMMAND gradcheck)
add_executable(optim tests/optim.c)
target_link_libraries(optim tensor)
add_test(NAME optim COMMAND optim)
add_executable(regularise tests/regularise.c)
target_link_libraries(regularise tensor)
add_test(NAME regularise COMMAND regularise)
add_executable(images tests/images.c)
target_link_libraries(images tensor)
add_test(NAME images COMMAND images)
add_executable(gguf tests/gguf.c)
target_link_libraries(gguf tensor)
add_test(NAME gguf COMMAND gguf)
add_executable(text tests/text.c)
target_link_libraries(text tensor)
add_test(NAME text COMMAND text)
add_executable(recurrent tests/recurrent.c)
target_link_libraries(recurrent tensor)
add_test(NAME recurrent COMMAND recurrent)
add_executable(attention tests/attention.c)
target_link_libraries(attention tensor)
add_test(NAME attention COMMAND attention)
add_executable(gpt tests/gpt.c)
target_link_libraries(gpt tensor)
add_test(NAME gpt COMMAND gpt)

# Examples
add_executable(xor examples/xor/main.c)
target_link_libraries(xor tensor)

add_executable(xor_nn examples/xor_nn/main.c)
target_link_libraries(xor_nn tensor)

add_executable(iris examples/iris/main.c)
target_link_libraries(iris tensor)

add_executable(mnist examples/mnist/main.c examples/mnist/mnist.c)
target_link_libraries(mnist tensor)

add_executable(optimisers examples/optimisers/main.c examples/mnist/mnist.c)
target_link_libraries(optimisers tensor)

add_executable(overfitting examples/overfitting/main.c examples/mnist/mnist.c)
target_link_libraries(overfitting tensor)

add_executable(conv examples/conv/main.c examples/mnist/mnist.c)
target_link_libraries(conv tensor)

add_executable(digits_train examples/digits/train.c examples/mnist/mnist.c)
target_link_libraries(digits_train tensor)

add_executable(digits examples/digits/main.c examples/mnist/mnist.c)
target_link_libraries(digits tensor)

add_executable(names examples/names/main.c examples/names/names.c)
target_link_libraries(names tensor)

add_executable(names_rnn examples/names_rnn/main.c examples/names/names.c)
target_link_libraries(names_rnn tensor)

add_executable(names_gru examples/names_gru/main.c examples/names/names.c)
target_link_libraries(names_gru tensor)

add_executable(names_attention examples/names_attention/main.c examples/names/names.c)
target_link_libraries(names_attention tensor)

add_executable(names_gpt examples/names_gpt/main.c examples/names/names.c)
target_link_libraries(names_gpt tensor)
