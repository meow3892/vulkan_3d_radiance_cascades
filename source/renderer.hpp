#pragma once

#include "asset_manager.hpp"
#include "gpu.hpp"
#include "shader_shared.h"

#include <SDL3/SDL_video.h>
#include <glm/ext/quaternion_float.hpp>
#include <glm/ext/vector_float3.hpp>
#include <vk_mem_alloc_raii.hpp>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <vector>

struct Camera
{
  glm::vec3 position;
  glm::quat rotation;
  float     fov;
  float     near;
  float     far;
};

struct DrawInfo
{
  Camera                   camera;
  bool                     isGBufferDebugViewEnabled;
  Shader::GBufferDebugView gBufferDebugView;
  float                    cascade0Spacing;
  float                    cascade0IntervalScale;
  uint32_t                 cascade0SubdivisionCount;
  uint32_t                 cascadeCount;
};

class Renderer
{
public:
  // ImGui colors are already sRGB encoded and sRGB swapchain view would encode them again, so we add UNORM swapchain view
  static constexpr vk::Format SWAPCHAIN_UNORM_FORMAT = vk::Format::eB8G8R8A8Unorm;

  Renderer(SDL_Window *const window, const Gpu &gpu, const AssetManager &assetManager);
  ~Renderer();

  void                                    onResize();
  void                                    draw(const DrawInfo &drawInfo);
  const Shader::RadianceCascadesCounters &getRadianceCascadesCounters() const;

private:
  SDL_Window *const   window_;
  const Gpu          &gpu_;
  const AssetManager &assetManager_;

  const vk::raii::CommandPool   commandPool_;
  const vk::raii::CommandBuffer commandBuffer_;
  const vk::raii::Fence         fence_;
  const vk::raii::Semaphore     acquireSemaphore_;

  const vk::raii::DescriptorSetLayout descriptorSetLayout_;
  const vk::raii::DescriptorPool      descriptorPool_;
  const vk::DescriptorSet             descriptorSet_;
  const vk::raii::PipelineLayout      pipelineLayout_;

  const vk::raii::Pipeline gBufferPipeline_;
  const vk::raii::Pipeline gBufferDebugPipeline_;
  const vk::raii::Pipeline insertCascade0ProbesPipeline_;
  const vk::raii::Pipeline linkUpperCascadeProbesPipeline_;
  const vk::raii::Pipeline traceProbeIntervalsPipeline_;
  const vk::raii::Pipeline deferredShadingPipeline_;
  const vk::raii::Pipeline tonemappingPipeline_;

  const vma::raii::Buffer cameraBuffer_;

  const vk::AccelerationStructureBuildSizesInfoKHR tlasBuildSizes_;
  const vma::raii::Buffer                          tlasInstanceBuffer_;
  const vma::raii::Buffer                          tlasBuffer_;
  const vma::raii::Buffer                          tlasScratchBuffer_;
  const vk::raii::AccelerationStructureKHR         tlas_;

  const vma::raii::Buffer radianceCascadesHashTableBuffer_;
  const vma::raii::Buffer radianceCascadesProbeArrayBuffer_;
  const vma::raii::Buffer radianceCascadesUpperProbeVisibilityMaskBuffer_;
  const vma::raii::Buffer radianceCascadesCounterBuffer_;
  const vma::raii::Buffer radianceCascadesDispatchCommandBuffer_;
  const vma::raii::Buffer radianceCascadesRadianceBuffer_;
  const vma::raii::Buffer radianceCascadesCounterReadbackBuffer_;

  vk::raii::SwapchainKHR           swapchain_{nullptr};
  vk::Extent2D                     swapchainExtent_;
  std::vector<vk::Image>           swapchainImages_;
  std::vector<vk::raii::ImageView> swapchainSrgbImageViews_;
  std::vector<vk::raii::ImageView> swapchainUnormImageViews_;
  std::vector<vk::raii::Semaphore> presentSemaphores_;
  bool                             isSwapchainOutdated_{false};

  vma::raii::Image    gBufferAlbedoImage_{nullptr};
  vk::raii::ImageView gBufferAlbedoImageView_{nullptr};
  vma::raii::Image    gBufferNormalImage_{nullptr};
  vk::raii::ImageView gBufferNormalImageView_{nullptr};
  vma::raii::Image    gBufferDepthImage_{nullptr};
  vk::raii::ImageView gBufferDepthImageView_{nullptr};
  vma::raii::Image    hdrTargetImage_{nullptr};
  vk::raii::ImageView hdrTargetImageView_{nullptr};

  Shader::RadianceCascadesCounters radianceCascadesCounters_{};

  void recreateSwapchain();
  void recreateRenderTargets();
};
