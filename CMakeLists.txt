cmake_minimum_required(VERSION 3.16)
project(BitStrata VERSION 5.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BITSTRATA_PORTABLE "Build with AVX2+FMA+POPCNT instead of -march=native" OFF)
option(BITSTRATA_SCALAR "Build pure scalar fallback without x86 SIMD flags" OFF)
option(BITSTRATA_RUNTIME_DISPATCH "Build shared library with x86_64 runtime SIMD dispatch" OFF)

find_package(Threads REQUIRED)

add_library(bitstrata INTERFACE)
target_include_directories(bitstrata INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bitstrata INTERFACE Threads::Threads)

set(BITSTRATA_WARN_FLAGS -Wall -Wextra -Wpedantic -Wshadow -Werror)
if(BITSTRATA_SCALAR)
    set(BITSTRATA_ARCH_FLAGS -DBITSTRATA_FORCE_SCALAR)
elseif(BITSTRATA_PORTABLE)
    set(BITSTRATA_ARCH_FLAGS -mavx2 -mfma -mpopcnt)
elseif(BITSTRATA_RUNTIME_DISPATCH)
    set(BITSTRATA_ARCH_FLAGS -DBITSTRATA_RUNTIME_DISPATCH)
else()
    set(BITSTRATA_ARCH_FLAGS -march=native)
endif()

add_library(bitstrata_shared SHARED src/bitstrata_c_api.cpp)
set_target_properties(bitstrata_shared PROPERTIES OUTPUT_NAME bitstrata)
target_link_libraries(bitstrata_shared PRIVATE bitstrata)
target_compile_options(bitstrata_shared PRIVATE -O3 -fPIC ${BITSTRATA_WARN_FLAGS} ${BITSTRATA_ARCH_FLAGS})

add_executable(test_bitstrata tests/test_bitstrata.cpp src/bitstrata_c_api.cpp)
target_link_libraries(test_bitstrata PRIVATE bitstrata)
target_compile_options(test_bitstrata PRIVATE -O3 ${BITSTRATA_WARN_FLAGS} ${BITSTRATA_ARCH_FLAGS})

add_executable(bench_bitstrata src/bench_bitstrata.cpp)
target_link_libraries(bench_bitstrata PRIVATE bitstrata)
target_compile_options(bench_bitstrata PRIVATE -O3 ${BITSTRATA_WARN_FLAGS} ${BITSTRATA_ARCH_FLAGS})

enable_testing()
add_test(NAME bitstrata_suite COMMAND test_bitstrata)
