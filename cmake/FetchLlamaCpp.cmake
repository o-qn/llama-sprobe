# FetchLlamaCpp.cmake — Non-fork upstream ggml-org/llama.cpp dependency
# Zero patches applied to llama.cpp. Supports offline local override via -DSPROBE_LLAMA_DIR.

set(SPROBE_LLAMA_CPP_REPO "https://github.com/ggml-org/llama.cpp.git" CACHE STRING "Upstream llama.cpp repository")
set(SPROBE_LLAMA_CPP_TAG  "4855beff56b2e741b77ff71b808f42189af8df03" CACHE STRING "Pinned verified llama.cpp commit SHA")
set(SPROBE_LLAMA_DIR      "" CACHE PATH "Optional local checkout of llama.cpp (offline override)")

# Configure llama.cpp build options before adding it
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   ON  CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)

if(SPROBE_ENABLE_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
else()
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
endif()

if(SPROBE_LLAMA_DIR AND EXISTS "${SPROBE_LLAMA_DIR}/CMakeLists.txt")
    message(STATUS "[llama-sprobe] Using local llama.cpp at: ${SPROBE_LLAMA_DIR}")
    add_subdirectory("${SPROBE_LLAMA_DIR}" "${CMAKE_BINARY_DIR}/_deps/llama_cpp-build" EXCLUDE_FROM_ALL)
    set(SPROBE_LLAMA_SOURCE_DIR "${SPROBE_LLAMA_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.cache/llama.cpp/CMakeLists.txt")
    message(STATUS "[llama-sprobe] Using cached local llama.cpp at: ${CMAKE_CURRENT_SOURCE_DIR}/.cache/llama.cpp")
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/.cache/llama.cpp" "${CMAKE_BINARY_DIR}/_deps/llama_cpp-build" EXCLUDE_FROM_ALL)
    set(SPROBE_LLAMA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.cache/llama.cpp")
else()
    include(FetchContent)
    message(STATUS "[llama-sprobe] Fetching upstream llama.cpp @ ${SPROBE_LLAMA_CPP_TAG}")
    FetchContent_Declare(
        llama_cpp
        GIT_REPOSITORY "${SPROBE_LLAMA_CPP_REPO}"
        GIT_TAG        "${SPROBE_LLAMA_CPP_TAG}"
        GIT_SHALLOW    FALSE
    )
    FetchContent_MakeAvailable(llama_cpp)
    set(SPROBE_LLAMA_SOURCE_DIR "${llama_cpp_SOURCE_DIR}")
endif()
