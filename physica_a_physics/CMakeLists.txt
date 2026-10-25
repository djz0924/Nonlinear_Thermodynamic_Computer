cmake_minimum_required(VERSION 3.18)
project(thermo_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(THERMO_ENABLE_MPI "Enable MPI support if MPI is available" ON)
option(THERMO_ENABLE_CUDA "Enable CUDA trajectory backend" OFF)

find_package(OpenMP REQUIRED)

set(THERMO_SOURCES
    src/thermo_single_neuron_omp.cpp
    src/thermo_network.cpp
    src/mnist_loader.cpp
    src/feature_extractor.cpp
    src/readout_trainer.cpp
    src/trainable_k.cpp
    src/response_spectrum.cpp
    src/main.cpp
)

if(THERMO_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND THERMO_SOURCES src/thermo_network_cuda.cu)
else()
    list(APPEND THERMO_SOURCES src/thermo_cuda_stub.cpp)
endif()

add_executable(thermo_cpp ${THERMO_SOURCES})
target_include_directories(thermo_cpp PRIVATE include)
target_compile_options(thermo_cpp PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3>)
target_link_libraries(thermo_cpp PRIVATE OpenMP::OpenMP_CXX)

if(THERMO_ENABLE_CUDA)
    target_compile_definitions(thermo_cpp PRIVATE THERMO_USE_CUDA=1)
    target_link_libraries(thermo_cpp PRIVATE CUDA::cudart CUDA::curand)
    set_target_properties(thermo_cpp PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION OFF
    )
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Good portable default. Override with -DCMAKE_CUDA_ARCHITECTURES=86 etc. for your GPU.
        set_property(TARGET thermo_cpp PROPERTY CUDA_ARCHITECTURES native)
    endif()
else()
    target_compile_definitions(thermo_cpp PRIVATE THERMO_USE_CUDA=0)
endif()

if(THERMO_ENABLE_MPI)
    find_package(MPI QUIET COMPONENTS CXX)
    if(MPI_CXX_FOUND)
        message(STATUS "MPI found: building with MPI support")
        target_compile_definitions(thermo_cpp PRIVATE THERMO_USE_MPI=1)
        target_link_libraries(thermo_cpp PRIVATE MPI::MPI_CXX)
    else()
        message(STATUS "MPI not found: building OpenMP-only version")
        target_compile_definitions(thermo_cpp PRIVATE THERMO_USE_MPI=0)
    endif()
else()
    message(STATUS "MPI disabled: building OpenMP-only version")
    target_compile_definitions(thermo_cpp PRIVATE THERMO_USE_MPI=0)
endif()
