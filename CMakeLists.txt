cmake_minimum_required(VERSION 3.20)
project(tensor VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(-Wall -Wextra)
endif()

# Library
add_library(tensor STATIC
    src/base/debug.c
    src/base/pool.c
    src/cpu/kernels.c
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

# Examples
add_executable(xor examples/xor/main.c)
target_link_libraries(xor tensor)

add_executable(xor_nn examples/xor_nn/main.c)
target_link_libraries(xor_nn tensor)

add_executable(iris examples/iris/main.c)
target_link_libraries(iris tensor)
