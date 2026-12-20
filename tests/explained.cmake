# Checks that every operation in tensor.h is explained in an example: there's a row for it in a
# table in one of the READMEs, which starts with its name:
#
#   | `tensor_add` | Adds each number to the one in the same place in another tensor |
#
# Only the examples which examples/README.md lists are read. The last of them, reference, doesn't
# explain anything: it has a row for everything in tensor.h and nn.h, and those for the operations
# link to the example which does. Run it with:
#
#   cmake -D ROOT=. -P tests/explained.cmake

# What's under OPERATIONS and TRAINING, down to the end of the header
file(READ ${ROOT}/include/tensor/tensor.h header)
string(FIND "${header}" "\n// OPERATIONS\n" start)
if(start EQUAL -1)
    message(FATAL_ERROR "tensor.h has no part called OPERATIONS")
endif()
string(SUBSTRING "${header}" ${start} -1 operations)
set(declared "\n[a-z][a-z0-9_]* [*]?tensor_[a-z0-9_]+[(]")
string(REGEX MATCHALL "${declared}" operations "${operations}")
string(REGEX MATCHALL "${declared}" all "${header}")
list(TRANSFORM operations REPLACE ".*(tensor_[a-z0-9_]+)[(]" "\\1")
list(TRANSFORM all REPLACE ".*(tensor_[a-z0-9_]+)[(]" "\\1")

# The rows of the tables, and which example each is in
file(READ ${ROOT}/examples/README.md examples)
string(REGEX MATCHALL "[(][a-z0-9_]+/README[.]md" examples "${examples}")
list(TRANSFORM examples REPLACE "[(](.*)/README[.]md" "\\1")
list(REMOVE_DUPLICATES examples)
set(explained)
set(explained_in)
set(problems)
list(REMOVE_ITEM examples reference)
foreach(example ${examples})
    file(READ ${ROOT}/examples/${example}/README.md text)
    string(REGEX MATCHALL "\n[|] `tensor_[a-z0-9_]+` [|]" rows "${text}")
    foreach(row ${rows})
        string(REGEX REPLACE ".*(tensor_[a-z0-9_]+).*" "\\1" name "${row}")
        list(APPEND explained ${name})
        list(APPEND explained_in ${example}/${name})
        if(NOT name IN_LIST all)
            string(APPEND problems "\n  ${name} is in a table in examples/${example}/README.md, but not in tensor.h")
        endif()
    endforeach()
endforeach()

foreach(name ${operations})
    if(NOT name IN_LIST explained)
        string(APPEND problems "\n  ${name} isn't in a table in any example's README.md")
    endif()
endforeach()

# The rows of the reference: "| [`tensor_add`](../tensors/README.md) |", or without a link
file(READ ${ROOT}/include/tensor/nn.h layers)
string(REGEX MATCHALL "\n[a-z][a-z0-9_]* [*]?nn_[a-z0-9_]+[(]" layers "${layers}")
list(TRANSFORM layers REPLACE ".*(nn_[a-z0-9_]+)[(]" "\\1")
file(READ ${ROOT}/examples/reference/README.md text)
string(REGEX MATCHALL "\n[|] [[]?`(tensor|nn)_[a-z0-9_]+`[^|]*[|]" rows "${text}")
set(listed)
foreach(row IN LISTS rows)
    string(REGEX REPLACE ".*`([a-z0-9_]+)`.*" "\\1" name "${row}")
    list(APPEND listed ${name})
    if(NOT name IN_LIST all AND NOT name IN_LIST layers)
        string(APPEND problems "\n  ${name} is in examples/reference/README.md, but not in tensor.h or nn.h")
    endif()
    if(name IN_LIST operations)
        string(REGEX REPLACE ".*[(][.][.]/([a-z0-9_]+)/README[.]md[)].*" "\\1" example "${row}")
        if(NOT "${example}/${name}" IN_LIST explained_in)
            string(APPEND problems "\n  ${name} in examples/reference/README.md doesn't link to an example which explains it")
        endif()
    endif()
endforeach()
foreach(name ${all} ${layers})
    if(NOT name IN_LIST listed)
        string(APPEND problems "\n  ${name} isn't in a table in examples/reference/README.md")
    endif()
endforeach()

list(LENGTH operations count)
list(LENGTH listed entries)
list(LENGTH examples read)
if(problems OR count EQUAL 0 OR read EQUAL 0)
    message(FATAL_ERROR "${count} operations, ${read} examples:${problems}")
endif()
message(STATUS "${count} operations are explained, in ${read} examples, and the reference has ${entries} functions")
