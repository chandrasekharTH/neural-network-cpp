cmake_minimum_required(VERSION 3.16)
project(NeuralNetworkCpp VERSION 1.0.0 LANGUAGES CXX)

# ── Standard ──────────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Compiler Warnings ─────────────────────────────────────────────────────────
if (MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O2)
endif()

# ── Include Directories ───────────────────────────────────────────────────────
include_directories(include)

# ── Main Executable ───────────────────────────────────────────────────────────
add_executable(nn_demo src/main.cpp)

# ── Google Test ───────────────────────────────────────────────────────────────
include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(test_nn tests/test_nn.cpp)
target_link_libraries(test_nn GTest::gtest_main)
target_include_directories(test_nn PRIVATE include)

include(GoogleTest)
gtest_discover_tests(test_nn)
