cmake_minimum_required(VERSION 3.18)
project(warpgate VERSION 7.1.0 LANGUAGES CXX CUDA)

# Default: T4 (sm_75) through Hopper. Override: cmake -DCMAKE_CUDA_ARCHITECTURES=75 ..
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
endif()
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit 11.2 REQUIRED)   # cudaMallocAsync needs CUDA >= 11.2

add_library(warpgate SHARED csrc/warpgate_kernels.cu)
target_include_directories(warpgate
  PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/csrc)
target_compile_definitions(warpgate PRIVATE WARPGATE_BUILDING_DLL)
target_compile_options(warpgate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(warpgate PUBLIC CUDA::cudart)
set_target_properties(warpgate PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON
  VERSION ${PROJECT_VERSION}
  SOVERSION 7)

add_executable(warpgate_capi_example examples/capi_roundtrip.cu)
target_link_libraries(warpgate_capi_example PRIVATE warpgate)
target_compile_definitions(warpgate_capi_example PRIVATE WARPGATE_USING_DLL)

include(GNUInstallDirs)
install(TARGETS warpgate LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                         RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
                         ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES include/warpgate_cuda.h include/warpgate_format.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
