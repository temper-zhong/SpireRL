cmake_minimum_required(VERSION 3.22)
project(spire_headless LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
file(TO_CMAKE_PATH "${STS_SOURCE}" STS_SOURCE)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

file(GLOB_RECURSE core_sources CONFIGURE_DEPENDS "${STS_SOURCE}/src/*.cpp")
add_library(sts_core STATIC ${core_sources})
target_include_directories(sts_core PUBLIC "${STS_SOURCE}/include" "${STS_SOURCE}/json/single_include")

pybind11_add_module(sts_env NO_EXTRAS "${STS_SOURCE}/bindings/sts_env.cpp")
target_link_libraries(sts_env PRIVATE sts_core)
pybind11_add_module(sts_features NO_EXTRAS sts_features.cpp)
target_link_libraries(sts_features PRIVATE sts_core)
# Keep the simulator's vector step serial within each process so that its
# OpenMP runtime does not conflict with PyTorch's. The four workers run in parallel.
if(MSVC)
    target_compile_options(sts_core PRIVATE /bigobj /permissive-)
else()
    # The MSVC-tested upstream relies on standard headers included transitively.
    target_compile_options(sts_core PRIVATE "SHELL:-include algorithm -include vector"
        -Wno-shift-count-overflow -Wno-shift-count-negative -Wno-switch)
endif()
