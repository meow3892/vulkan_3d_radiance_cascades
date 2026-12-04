cmake_minimum_required(VERSION 4.0)
project(Vulkan3DRadianceCascades)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

find_package(Vulkan REQUIRED)

include(FetchContent)

FetchContent_Declare(
  fastgltf
  URL      https://github.com/spnda/fastgltf/archive/refs/tags/v1.0.1.tar.gz
  URL_HASH SHA256=8399c5ed2cd90d0aef0704e65c02be59f866a9baf56bdc310cb647a6744ead94
  EXCLUDE_FROM_ALL
)

FetchContent_Declare(
  glm
  URL      https://github.com/g-truc/glm/releases/download/1.0.3/glm-1.0.3.zip
  URL_HASH SHA256=1c0a0fced9b0d87c7b7bc94e40be490cff6d4c83c25db8488d8f33754e7fdeb2
  EXCLUDE_FROM_ALL
)
set(GLM_BUILD_LIBRARY OFF)

FetchContent_Declare(
  imgui
  URL      https://github.com/ocornut/imgui/archive/refs/tags/v1.93.0.tar.gz
  URL_HASH SHA256=f7bf6bc76e5d79d40d751096663e6c5d18daf08129dd52e7f7b09e4251c8eeee
  EXCLUDE_FROM_ALL
)

FetchContent_Declare(
  SDL3
  URL      https://github.com/libsdl-org/SDL/releases/download/release-3.4.20/SDL3-3.4.20.tar.gz
  URL_HASH SHA256=f3bb06f55bed9557227a700af2ea62e49497ebdf58037732a731a5fb3ef8581f
  EXCLUDE_FROM_ALL
)

FetchContent_Declare(
  VulkanMemoryAllocator-Hpp
  URL      https://github.com/YaaZ/VulkanMemoryAllocator-Hpp/releases/download/v3.5.0%2B1/VulkanMemoryAllocator-Hpp-3.5.0.tar.gz
  URL_HASH SHA256=b8d8d00e9575a6ce8c217bb6857bacf391212cae21f2c22695beb9609f2ef4a0
  EXCLUDE_FROM_ALL
)

FetchContent_MakeAvailable(
  fastgltf
  glm
  imgui
  SDL3
  VulkanMemoryAllocator-Hpp
)

add_library(imgui STATIC)
add_library(imgui::imgui ALIAS imgui)

target_sources(
  imgui
  PRIVATE
    "${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp"
    "${imgui_SOURCE_DIR}/imgui.cpp"
    "${imgui_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
)

target_include_directories(
  imgui
  PUBLIC
    "${imgui_SOURCE_DIR}"
    "${imgui_SOURCE_DIR}/backends"
)

target_link_libraries(
  imgui
  PUBLIC
    SDL3::SDL3
    Vulkan::Vulkan
)

add_executable(vulkan_3d_radiance_cascades)

target_link_libraries(
  vulkan_3d_radiance_cascades
  PRIVATE
    fastgltf::fastgltf
    glm::glm
    imgui::imgui
    SDL3::SDL3
    Vulkan::Vulkan
    VulkanMemoryAllocator-Hpp::VulkanMemoryAllocator-Hpp
)

target_include_directories(
  vulkan_3d_radiance_cascades
  PRIVATE
    "shader/"
)

target_sources(
  vulkan_3d_radiance_cascades
  PRIVATE
    "source/asset_manager.cpp"
    "source/gpu.cpp"
    "source/imgui_backend.cpp"
    "source/main.cpp"
    "source/renderer.cpp"
    "source/vma.cpp"
)

target_compile_definitions(
  vulkan_3d_radiance_cascades
  PRIVATE
    VULKAN_HPP_HANDLE_ERROR_OUT_OF_DATE_AS_SUCCESS
    VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
)

# TARGET_FILE_DIR instead of CMAKE_RUNTIME_OUTPUT_DIRECTORY, multi config generators place exe in bin/$<CONFIG> while single config generators place it in bin/
add_custom_target(
  assets
  COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different
    "${PROJECT_SOURCE_DIR}/asset"
    "$<TARGET_FILE_DIR:vulkan_3d_radiance_cascades>/asset"
)
add_dependencies(vulkan_3d_radiance_cascades assets)

find_program(SLANGC_EXECUTABLE slangc HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
set(SHADER_DIRECTORY "${PROJECT_BINARY_DIR}/shader")

set(
  SHADERS
  g_buffer
  g_buffer_debug
  radiance_cascades
  tonemapping
)

# OUTPUT doesn't support TARGET_FILE_DIR, we compile shaders then copy
foreach(SHADER IN LISTS SHADERS)
  add_custom_command(
    OUTPUT "${SHADER_DIRECTORY}/${SHADER}.spv"
    COMMAND ${SLANGC_EXECUTABLE} "${PROJECT_SOURCE_DIR}/shader/${SHADER}.slang"
      -target spirv
      -fvk-use-entrypoint-name
      -fvk-use-scalar-layout
      -matrix-layout-column-major
      -o "${SHADER_DIRECTORY}/${SHADER}.spv"
      -depfile "${PROJECT_BINARY_DIR}/${SHADER}.d"
    MAIN_DEPENDENCY "${PROJECT_SOURCE_DIR}/shader/${SHADER}.slang"
    DEPFILE "${PROJECT_BINARY_DIR}/${SHADER}.d"
  )
  list(APPEND SHADER_OUTPUTS "${SHADER_DIRECTORY}/${SHADER}.spv")
endforeach()

add_custom_target(
  shaders
  COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different
    "${SHADER_DIRECTORY}"
    "$<TARGET_FILE_DIR:vulkan_3d_radiance_cascades>/shader"
  DEPENDS ${SHADER_OUTPUTS}
)
add_dependencies(vulkan_3d_radiance_cascades shaders)