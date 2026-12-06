cmake_minimum_required(VERSION 3.28)

# Build GPU code for the RTX 4090 Laptop (compute capability 8.9) only.
# Set before project() so CMake doesn't pick a default first.
set(CMAKE_CUDA_ARCHITECTURES 89)

project(inference_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Lets editors (VS Code, clangd) see the exact compile flags.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)


add_library(engine STATIC kernels/vector_add.cu)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(engine PUBLIC CUDA::cudart)
target_include_directories(engine PUBLIC kernels)

add_executable(infer apps/infer.cpp)
target_link_libraries(infer PRIVATE engine)

# GoogleTest
include(FetchContent)
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(tests tests/test_vector_add.cpp)
target_link_libraries(tests PRIVATE engine GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(tests)