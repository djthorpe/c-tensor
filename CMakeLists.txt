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
if(EMSCRIPTEN)
    # What's needed for debugging is much larger than the code, and a page downloads it
    set(CMAKE_C_FLAGS_RELWITHDEBINFO "-O3")
endif()

# Use the GPU of a Mac (Apple silicon), through Metal
option(CTENSOR_METAL "Run large matrix multiplies on the GPU with Metal" OFF)

include(GNUInstallDirs)

# Library
add_library(tensor STATIC
    src/base/debug.c
    src/base/pool.c
    src/kernel/cpu/kernels.c
    src/kernel/cpu/packed.c
    src/gguf/gguf.c
    src/math/rand.c
    src/nn/nn.c
    src/tensor/autograd.c
    src/tensor/lazy.c
    src/tensor/ops.c
    src/tensor/tensor.c
    src/text/bpe.c
    src/text/grammar.c
    src/text/unicode.c
)
target_include_directories(tensor
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${CMAKE_CURRENT_LIST_DIR}/src
)
find_library(MATH_LIBRARY m)
if(MATH_LIBRARY)
    target_link_libraries(tensor PUBLIC m)
    set(PC_LIBS "-lm")
endif()

# WebAssembly, for a web browser or Node. All of them can work on several numbers at once.
if(EMSCRIPTEN)
    target_compile_options(tensor PRIVATE -msimd128)
endif()

if(CTENSOR_METAL)
    if(NOT APPLE OR EMSCRIPTEN)
        message(FATAL_ERROR "CTENSOR_METAL needs a Mac")
    endif()
    enable_language(OBJC)
    target_compile_definitions(tensor PRIVATE CTENSOR_METAL)
    target_sources(tensor PRIVATE src/kernel/metal/metal.m)
    set_source_files_properties(src/kernel/metal/metal.m PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(tensor PUBLIC "-framework Foundation" "-framework Metal")
    string(APPEND PC_LIBS " -framework Foundation -framework Metal")

    # Put the source of the kernels inside the library, as an array of bytes. It's
    # compiled when a program runs, so this doesn't need Xcode.
    set(KERNELS ${CMAKE_CURRENT_LIST_DIR}/src/kernel/metal/kernels.metal)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${KERNELS})
    file(READ ${KERNELS} KERNELS_HEX HEX)
    string(REGEX REPLACE "(..)" "0x\\1," KERNELS_HEX "${KERNELS_HEX}")
    file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/kernels_metal.h
        CONTENT "static const unsigned char kernels_metal[] = {@KERNELS_HEX@};\n" @ONLY)
    target_include_directories(tensor PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
endif()

# Install the library, the headers, and what pkg-config and CMake need to find them:
# cmake --install build --prefix /usr/local
#
# tensor.pc finds the rest from where it is itself, so the folder can be moved. That can't
# be done when CMAKE_INSTALL_LIBDIR is a whole path, and not a folder inside the prefix.
if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
else()
    file(RELATIVE_PATH PC_PREFIX "/${CMAKE_INSTALL_LIBDIR}/pkgconfig" /)
    string(REGEX REPLACE "/$" "" PC_PREFIX "\${pcfiledir}/${PC_PREFIX}")
endif()
foreach(DIR LIBDIR INCLUDEDIR)
    set(PC_${DIR} "${CMAKE_INSTALL_${DIR}}")
    if(NOT IS_ABSOLUTE "${PC_${DIR}}")
        string(PREPEND PC_${DIR} "\${prefix}/")
    endif()
endforeach()
configure_file(cmake/tensor.pc.in tensor.pc @ONLY)
include(CMakePackageConfigHelpers)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/tensor-config-version.cmake COMPATIBILITY SameMinorVersion)
install(TARGETS tensor EXPORT tensor)
install(DIRECTORY include/tensor TYPE INCLUDE FILES_MATCHING PATTERN "*.h")
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/tensor.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
install(EXPORT tensor FILE tensor-config.cmake NAMESPACE tensor:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/tensor)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/tensor-config-version.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/tensor)

# For JavaScript: tensor.js, which has the library and src/wasm/tensor.js in one file
if(EMSCRIPTEN)
    find_program(NODE node REQUIRED NO_CMAKE_FIND_ROOT_PATH)
    set(BRIDGE ${CMAKE_CURRENT_BINARY_DIR}/bridge)
    file(MAKE_DIRECTORY ${BRIDGE})
    file(GLOB HEADERS CONFIGURE_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/include/tensor/*.h)
    add_custom_command(OUTPUT ${BRIDGE}/exports.txt ${BRIDGE}/signatures.js
        COMMAND ${NODE} ${CMAKE_CURRENT_LIST_DIR}/src/wasm/signatures.mjs ${BRIDGE} ${HEADERS}
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/src/wasm/signatures.mjs ${HEADERS})
    add_custom_target(bridge DEPENDS ${BRIDGE}/exports.txt ${BRIDGE}/signatures.js)

    # The linker keeps every function in exports.txt. SINGLE_FILE puts the WebAssembly inside
    # the JavaScript, as a page which isn't on a web server can't load it.
    file(CONFIGURE OUTPUT ${BRIDGE}/empty.c CONTENT "")
    add_executable(tensor_js ${BRIDGE}/empty.c)
    add_dependencies(tensor_js bridge)
    set_target_properties(tensor_js PROPERTIES OUTPUT_NAME tensor
        LINK_DEPENDS "${BRIDGE}/exports.txt;${BRIDGE}/signatures.js;${CMAKE_CURRENT_LIST_DIR}/src/wasm/tensor.js")
    target_link_libraries(tensor_js PRIVATE tensor)
    target_link_options(tensor_js PRIVATE --no-entry -sSINGLE_FILE -sMODULARIZE -sEXPORT_NAME=tensor_module
        -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB
        -sEXPORTED_FUNCTIONS=@${BRIDGE}/exports.txt -sEXPORTED_RUNTIME_METHODS=HEAPU8,UTF8ToString
        "SHELL:--extern-post-js \"${BRIDGE}/signatures.js\""
        "SHELL:--extern-post-js \"${CMAKE_CURRENT_LIST_DIR}/src/wasm/tensor.js\"")
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/tensor.js DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()

# The rest is only for this project, and not for one which adds this folder to its own
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    return()
endif()

# A program for WebAssembly starts with 16 MB, and only gets more if it asks for it. 4 GB
# is the most there can be.
if(EMSCRIPTEN)
    add_link_options(-sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB)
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
add_executable(bpe tests/bpe.c)
target_link_libraries(bpe tensor)
add_test(NAME bpe COMMAND bpe)
add_executable(grammar_rules tests/grammar.c)
target_link_libraries(grammar_rules tensor)
add_test(NAME grammar COMMAND grammar_rules)
add_executable(gpt2_file tests/gpt2_file.c examples/gpt2/gpt2.c)
target_link_libraries(gpt2_file tensor)
add_test(NAME gpt2_file COMMAND gpt2_file)

add_executable(llama_file tests/llama_file.c examples/evaluation/llama.c)
target_link_libraries(llama_file tensor)
add_test(NAME llama_file COMMAND llama_file)
add_executable(lazy_list tests/lazy_list.c)
target_link_libraries(lazy_list tensor)
add_test(NAME lazy_list COMMAND lazy_list)
add_executable(quantise tests/quantise.c)
target_link_libraries(quantise tensor)
add_test(NAME quantise COMMAND quantise)
add_test(NAME explained COMMAND ${CMAKE_COMMAND} -D ROOT=${CMAKE_CURRENT_LIST_DIR} -P ${CMAKE_CURRENT_LIST_DIR}/tests/explained.cmake)
if(CTENSOR_METAL)
    add_executable(metal_kernels tests/metal_kernels.c)
    target_link_libraries(metal_kernels tensor)
    target_compile_definitions(metal_kernels PRIVATE CTENSOR_METAL)
    target_compile_definitions(lazy_list PRIVATE CTENSOR_METAL) # It also uses the kernels directly
    add_test(NAME metal_kernels COMMAND metal_kernels)
endif()

# Examples
add_executable(tensors examples/tensors/main.c)
target_link_libraries(tensors tensor)

add_executable(matmul examples/matmul/main.c)
target_link_libraries(matmul tensor)

add_executable(line examples/line/main.c)
target_link_libraries(line tensor)

add_executable(activations examples/activations/main.c)
target_link_libraries(activations tensor)

add_executable(norm examples/norm/main.c)
target_link_libraries(norm tensor)

add_executable(xor examples/xor/main.c)
target_link_libraries(xor tensor)
if(EMSCRIPTEN)
    add_test(NAME browser COMMAND ${NODE} ${CMAKE_CURRENT_LIST_DIR}/tests/browser.js $<TARGET_FILE:tensor_js>)
endif()

add_executable(xor_nn examples/xor_nn/main.c)
target_link_libraries(xor_nn tensor)

add_executable(softmax examples/softmax/main.c)
target_link_libraries(softmax tensor)

add_executable(iris examples/iris/main.c)
target_link_libraries(iris tensor)

add_executable(mnist examples/mnist/main.c examples/mnist/mnist.c)
target_link_libraries(mnist tensor)

add_executable(optimisers examples/optimisers/main.c examples/mnist/mnist.c)
target_link_libraries(optimisers tensor)

add_executable(overfitting examples/overfitting/main.c examples/mnist/mnist.c)
target_link_libraries(overfitting tensor)

add_executable(filters examples/filters/main.c)
target_link_libraries(filters tensor)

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

add_executable(metal examples/metal/main.c)
target_link_libraries(metal tensor)

add_executable(tokens examples/tokens/main.c examples/tokens/books.c)
target_link_libraries(tokens tensor)

add_executable(books_gpt_train examples/books_gpt/train.c examples/tokens/books.c)
target_link_libraries(books_gpt_train tensor)

add_executable(books_gpt examples/books_gpt/main.c)
target_link_libraries(books_gpt tensor)

add_executable(turns examples/turns/main.c)
target_link_libraries(turns tensor)

add_executable(faster_writing examples/faster_writing/main.c)
target_link_libraries(faster_writing tensor)

add_executable(lazy examples/lazy/main.c)
target_link_libraries(lazy tensor)

add_executable(gpt2 examples/gpt2/main.c examples/gpt2/gpt2.c)
target_link_libraries(gpt2 tensor)

add_executable(finetune_train examples/finetune/train.c examples/finetune/finetune.c examples/finetune/facts.c examples/gpt2/gpt2.c examples/tokens/books.c)
target_link_libraries(finetune_train tensor)

add_executable(finetune examples/finetune/main.c examples/gpt2/gpt2.c)
target_link_libraries(finetune tensor)

add_executable(instruct_train examples/instruct/train.c examples/instruct/instruct.c examples/instruct/dolly.c examples/finetune/facts.c examples/finetune/finetune.c examples/gpt2/gpt2.c)
target_link_libraries(instruct_train tensor)

add_executable(instruct examples/instruct/main.c examples/instruct/instruct.c examples/gpt2/gpt2.c)
target_link_libraries(instruct tensor)

add_executable(preference examples/preference/main.c examples/preference/pairs.c examples/instruct/instruct.c examples/instruct/dolly.c examples/finetune/facts.c examples/finetune/finetune.c)
target_link_libraries(preference tensor)

add_executable(search_train examples/search/train.c examples/search/search.c examples/search/squad.c examples/gpt2/gpt2.c)
target_link_libraries(search_train tensor)

add_executable(search examples/search/main.c examples/search/search.c examples/search/squad.c examples/instruct/instruct.c examples/gpt2/gpt2.c)
target_link_libraries(search tensor)

add_executable(tools_train examples/tools/train.c examples/tools/tools.c examples/instruct/instruct.c examples/instruct/dolly.c examples/finetune/facts.c examples/finetune/finetune.c)
target_link_libraries(tools_train tensor)

add_executable(tools examples/tools/main.c examples/tools/tools.c examples/instruct/instruct.c examples/instruct/dolly.c examples/finetune/facts.c examples/finetune/finetune.c)
target_link_libraries(tools tensor)

add_executable(rotate examples/rotate/main.c)
target_link_libraries(rotate tensor)

add_executable(evaluation examples/evaluation/main.c examples/evaluation/test.c examples/evaluation/chat.c examples/evaluation/llama.c examples/tools/tools.c examples/search/squad.c examples/instruct/instruct.c examples/instruct/dolly.c examples/finetune/facts.c examples/finetune/finetune.c)
target_link_libraries(evaluation tensor)

add_executable(grammar examples/grammar/main.c examples/instruct/instruct.c examples/finetune/facts.c examples/finetune/finetune.c)
target_link_libraries(grammar tensor)

add_executable(sampling examples/sampling/main.c examples/finetune/facts.c examples/finetune/finetune.c examples/gpt2/gpt2.c)
target_link_libraries(sampling tensor)

add_executable(quantisation examples/quantisation/main.c examples/tokens/books.c)
target_link_libraries(quantisation tensor)
