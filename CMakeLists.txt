cmake_minimum_required(VERSION 4.0)
project(Vulkan3DRadianceCascades)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

find_package(Vulkan REQUIRED)

include(FetchContent)

FetchContent_Declare(
  SDL3
  URL      https://github.com/libsdl-org/SDL/releases/download/release-3.4.20/SDL3-3.4.20.tar.gz
  URL_HASH SHA256=f3bb06f55bed9557227a700af2ea62e49497ebdf58037732a731a5fb3ef8581f
  EXCLUDE_FROM_ALL
)

FetchContent_MakeAvailable(SDL3)

add_executable(vulkan_3d_radiance_cascades)

target_link_libraries(
  vulkan_3d_radiance_cascades
  PRIVATE
    SDL3::SDL3
    Vulkan::Vulkan
)

target_sources(
  vulkan_3d_radiance_cascades
  PRIVATE
    "source/gpu.cpp"
    "source/main.cpp"
    "source/renderer.cpp"
)

target_compile_definitions(
  vulkan_3d_radiance_cascades
  PRIVATE
    VULKAN_HPP_HANDLE_ERROR_OUT_OF_DATE_AS_SUCCESS
    VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
)
