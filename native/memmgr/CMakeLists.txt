cmake_minimum_required(VERSION 3.27)
project(diffkv_memmgr LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)

# metal-cpp ships inside the MLX wheel.
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
    "import pathlib, mlx.core as m; print(pathlib.Path(m.__file__).parent / 'include' / 'metal_cpp')"
  OUTPUT_VARIABLE METAL_CPP_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)

set(METALLIB ${CMAKE_CURRENT_BINARY_DIR}/memmgr.metallib)
add_custom_command(
  OUTPUT ${METALLIB}
  COMMAND xcrun -sdk macosx metal -c ${CMAKE_CURRENT_SOURCE_DIR}/kernels/memmgr.metal
          -o ${CMAKE_CURRENT_BINARY_DIR}/memmgr.air
  COMMAND xcrun -sdk macosx metallib ${CMAKE_CURRENT_BINARY_DIR}/memmgr.air -o ${METALLIB}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/memmgr.metal)
add_custom_target(metallib ALL DEPENDS ${METALLIB})

add_library(memmgr_core STATIC
  src/metal_impl.cpp
  src/layout.cpp
  src/state.cpp
  src/inputs.cpp
  src/payload.cpp
  src/gpu_manager.cpp
  src/thread_pool.cpp
  src/cpu_manager.cpp)
target_include_directories(memmgr_core PUBLIC include ${METAL_CPP_DIR})
target_compile_definitions(memmgr_core PUBLIC MEMMGR_METALLIB="${METALLIB}")
target_link_libraries(memmgr_core PUBLIC "-framework Metal" "-framework Foundation")
set_target_properties(memmgr_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_dependencies(memmgr_core metallib)

nanobind_add_module(diffkv_memmgr src/bindings.cpp)
target_link_libraries(diffkv_memmgr PRIVATE memmgr_core)
# Built straight into src/ so pytest (pythonpath = src) imports it.
set_target_properties(diffkv_memmgr PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../../src)

add_executable(memmgr_bench bench/bench.cpp)
target_link_libraries(memmgr_bench PRIVATE memmgr_core)
