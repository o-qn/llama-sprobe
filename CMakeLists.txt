cmake_minimum_required(VERSION 3.24)
project(llama-sprobe VERSION 0.1.0 LANGUAGES C CXX)

# Keep llama.cpp on its native C++17 unity build (prevents CMake 4.x C++20 module scanning from disabling UNITY_BUILD)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SPROBE_ENABLE_CUDA  "Enable CUDA SM 8.6 fused probe kernels and llama.cpp CUDA backend" ON)
option(SPROBE_BUILD_TESTS  "Build Catch2 unit & integration tests" ON)
option(SPROBE_BUILD_APPS   "Build CLI, dump, bench, and preflight apps" ON)

if(SPROBE_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "Target CUDA architectures (Ampere RTX 3080 Ti = 86)")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

include(cmake/FetchLlamaCpp.cmake)

# Core library: libsprobe
set(SPROBE_SOURCES
    src/format.cpp
    src/probe_model.cpp
    src/backend_cpu_simd.cpp
    src/prefill_guard.cpp
)

if(SPROBE_ENABLE_CUDA)
    list(APPEND SPROBE_SOURCES src/backend_cuda.cu)
endif()

add_library(sprobe STATIC ${SPROBE_SOURCES})
add_library(sprobe::sprobe ALIAS sprobe)

target_include_directories(sprobe
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(sprobe
    PUBLIC
        llama
        ggml
)

target_compile_features(sprobe PUBLIC cxx_std_20)
target_compile_options(sprobe PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)

if(SPROBE_ENABLE_CUDA)
    target_compile_definitions(sprobe PUBLIC SPROBE_HAS_CUDA=1)
    target_link_libraries(sprobe PUBLIC CUDA::cudart CUDA::cublas)
    set_target_properties(sprobe PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION OFF
    )
endif()

if(SPROBE_BUILD_APPS)
    add_executable(sprobe-preflight apps/sprobe_preflight.cpp)
    target_link_libraries(sprobe-preflight PRIVATE sprobe)

    add_executable(sprobe-dump apps/sprobe_dump.cpp)
    target_link_libraries(sprobe-dump PRIVATE sprobe)
endif()

if(SPROBE_BUILD_TESTS)
    enable_testing()
    add_executable(sprobe-unit-tests tests/test_core.cpp)
    target_link_libraries(sprobe-unit-tests PRIVATE sprobe)
    add_test(NAME sprobe_core_tests COMMAND sprobe-unit-tests)
endif()
