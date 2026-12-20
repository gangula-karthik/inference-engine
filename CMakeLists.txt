cmake_minimum_required(VERSION 3.24)
project(inference_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_library(FOUNDATION Foundation REQUIRED)
find_library(METAL Metal REQUIRED)
find_library(METALKIT MetalKit REQUIRED)
find_library(QUARTZCORE QuartzCore REQUIRED)

include(FetchContent)

FetchContent_Declare(
  mlx
  GIT_REPOSITORY https://github.com/ml-explore/mlx.git
  GIT_TAG v0.33.0
)
set(MLX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(MLX_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(mlx)

FetchContent_Declare(
  simdjson
  GIT_REPOSITORY https://github.com/simdjson/simdjson.git
  GIT_TAG v3.13.0
)
FetchContent_MakeAvailable(simdjson)

FetchContent_Declare(
  httplib
  GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
  GIT_TAG v0.20.1
)
FetchContent_MakeAvailable(httplib)

FetchContent_Declare(
  doctest
  GIT_REPOSITORY https://github.com/doctest/doctest.git
  GIT_TAG v2.4.12
)
FetchContent_MakeAvailable(doctest)

add_library(engine
  src/core/gpu_stream.cpp
  src/core/model_config.cpp
  src/tokenizer/bpe_tokenizer.cpp
  src/chat/template.cpp
  src/model/safetensors.cpp
  src/model/dequant.cpp
  src/model/metal_io_loader.cpp
  src/model/omlx_adapter.cpp
  src/model/weights.cpp
  src/model/attention.cpp
  src/model/sconv.cpp
  src/model/moe.cpp
  src/model/model.cpp
  src/cache/block_pool.cpp
  src/cache/kv_cache.cpp
  src/runtime/session.cpp
  src/runtime/scheduler.cpp
  src/runtime/engine.cpp
  src/sampling/samplers.cpp
  src/ui/repl.cpp
  src/server/metrics.cpp
  src/server/oai_api.cpp
  src/server/server.cpp
)
target_link_libraries(engine PUBLIC mlx simdjson::simdjson httplib)
target_include_directories(engine PUBLIC src ${CMAKE_CURRENT_BINARY_DIR})

add_executable(inkling src/main.cpp)
target_link_libraries(inkling PRIVATE engine)

add_executable(memprobe tools/memprobe.cpp)
target_link_libraries(memprobe PRIVATE engine)
add_executable(parity_probe tools/parity_probe.cpp)
target_link_libraries(parity_probe PRIVATE engine)
add_executable(batch_probe tools/batch_probe.cpp)
target_link_libraries(batch_probe PRIVATE engine)

enable_testing()
add_executable(engine_tests
  tests/test_main.cpp
  tests/test_config.cpp
  tests/test_weights.cpp
  tests/test_forward.cpp
  tests/test_cache.cpp
  tests/test_runtime.cpp
  tests/test_tokenizer.cpp
  tests/test_sampling.cpp
  tests/test_server.cpp
)
target_link_libraries(engine_tests PRIVATE engine doctest::doctest simdjson::simdjson)
target_include_directories(engine_tests PRIVATE src)
add_test(NAME engine_tests COMMAND engine_tests)
