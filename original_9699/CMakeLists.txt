cmake_minimum_required(VERSION 3.18)
project(thermo_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(THERMO_ENABLE_MPI "Enable MPI support if MPI is available" ON)
option(THERMO_ENABLE_CUDA "Enable CUDA trajectory backend" OFF)
option(THERMO_BUILD_TESTS "Build reproducibility and numerical tests" ON)

find_package(OpenMP REQUIRED)

if(THERMO_ENABLE_MPI)
    find_package(MPI QUIET COMPONENTS CXX)
endif()

if(THERMO_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

function(configure_thermo_target target_name)
    target_include_directories(${target_name} PRIVATE include)
    target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3>)
    target_link_libraries(${target_name} PRIVATE OpenMP::OpenMP_CXX)

    if(THERMO_ENABLE_MPI AND MPI_CXX_FOUND)
        target_compile_definitions(${target_name} PRIVATE THERMO_USE_MPI=1)
        target_link_libraries(${target_name} PRIVATE MPI::MPI_CXX)
    else()
        target_compile_definitions(${target_name} PRIVATE THERMO_USE_MPI=0)
    endif()

    if(THERMO_ENABLE_CUDA)
        target_compile_definitions(${target_name} PRIVATE THERMO_USE_CUDA=1)
        target_link_libraries(${target_name} PRIVATE CUDA::cudart CUDA::curand)
        set_target_properties(${target_name} PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_SEPARABLE_COMPILATION OFF
        )
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set_property(TARGET ${target_name} PROPERTY CUDA_ARCHITECTURES native)
        endif()
    else()
        target_compile_definitions(${target_name} PRIVATE THERMO_USE_CUDA=0)
    endif()
endfunction()

set(THERMO_SOURCES
    src/thermo_single_neuron_omp.cpp
    src/thermo_network.cpp
    src/mnist_loader.cpp
    src/feature_extractor.cpp
    src/readout_trainer.cpp
    src/trainable_k.cpp
    src/response_spectrum.cpp
    src/moment_statistics.cpp
    src/main.cpp
)

if(THERMO_ENABLE_CUDA)
    list(APPEND THERMO_SOURCES
        src/thermo_network_cuda.cu
        src/moment_statistics_cuda.cu
    )
else()
    list(APPEND THERMO_SOURCES
        src/thermo_cuda_stub.cpp
        src/moment_statistics_cuda_stub.cpp
    )
endif()

add_executable(thermo_cpp ${THERMO_SOURCES})
configure_thermo_target(thermo_cpp)

# Paper-v2 extractor.  This executable uses the unified raw-moment accumulator
# and is the only extractor used by the locked validation/test protocol.
set(PAPER_V2_SOURCES
    src/paper_v2_main.cpp
    src/mnist_loader.cpp
    src/weight_io_v2.cpp
    src/moment_statistics.cpp
)
if(THERMO_ENABLE_CUDA)
    list(APPEND PAPER_V2_SOURCES src/moment_statistics_cuda.cu)
else()
    list(APPEND PAPER_V2_SOURCES src/moment_statistics_cuda_stub.cpp)
endif()

add_executable(thermo_paper_v2 ${PAPER_V2_SOURCES})
configure_thermo_target(thermo_paper_v2)

if(THERMO_BUILD_TESTS)
    enable_testing()

    add_executable(test_quadratic_exact_mean tests/test_quadratic_exact_mean.cpp)
    target_include_directories(test_quadratic_exact_mean PRIVATE include)
    add_test(NAME quadratic_exact_mean COMMAND test_quadratic_exact_mean)

    add_executable(test_moment_basis
        tests/test_moment_basis.cpp
        src/moment_statistics.cpp
        src/moment_statistics_cuda_stub.cpp
    )
    target_include_directories(test_moment_basis PRIVATE include)
    target_link_libraries(test_moment_basis PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(test_moment_basis PRIVATE THERMO_USE_CUDA=0 THERMO_USE_MPI=0)
    add_test(NAME moment_basis COMMAND test_moment_basis)

    add_executable(test_thread_reproducibility
        tests/test_thread_reproducibility.cpp
        src/moment_statistics.cpp
        src/moment_statistics_cuda_stub.cpp
    )
    target_include_directories(test_thread_reproducibility PRIVATE include)
    target_link_libraries(test_thread_reproducibility PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(test_thread_reproducibility PRIVATE THERMO_USE_CUDA=0 THERMO_USE_MPI=0)
    add_test(NAME thread_reproducibility COMMAND test_thread_reproducibility)

    if(THERMO_ENABLE_CUDA)
        add_executable(test_cpu_cuda_moments
            tests/test_cpu_cuda_moments.cpp
            src/moment_statistics.cpp
            src/moment_statistics_cuda.cu
        )
        configure_thermo_target(test_cpu_cuda_moments)
        add_test(NAME cpu_cuda_moments COMMAND test_cpu_cuda_moments)
    endif()

    add_executable(test_readout_standardization
        tests/test_readout_standardization.cpp
        src/readout_trainer.cpp
    )
    target_include_directories(test_readout_standardization PRIVATE include)
    target_link_libraries(test_readout_standardization PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(test_readout_standardization PRIVATE THERMO_USE_MPI=0 THERMO_USE_CUDA=0)
    add_test(NAME readout_standardization COMMAND test_readout_standardization)
endif()

message(STATUS "THERMO_ENABLE_MPI=${THERMO_ENABLE_MPI}, MPI_CXX_FOUND=${MPI_CXX_FOUND}")
message(STATUS "THERMO_ENABLE_CUDA=${THERMO_ENABLE_CUDA}")
message(STATUS "THERMO_BUILD_TESTS=${THERMO_BUILD_TESTS}")
