#include "renderer.hpp"

#include "asset_manager.hpp"
#include "gpu.hpp"
#include "shader_shared.h"

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_iostream.h>
#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_video.h>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_float3x4.hpp>
#include <glm/ext/matrix_float4x4.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/ext/quaternion_common.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/matrix.hpp>
#include <imgui.h>
#include <imgui_impl_vulkan.h>
#include <vk_mem_alloc_enums.hpp>
#include <vk_mem_alloc_raii.hpp>
#include <vk_mem_alloc_structs.hpp>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

// Latency is not the focus, aim for triple buffering
static constexpr uint32_t             SWAPCHAIN_IMAGE_COUNT = 3;
static constexpr vk::SurfaceFormatKHR SWAPCHAIN_SURFACE_FORMAT{
    .format     = vk::Format::eB8G8R8A8Srgb,
    .colorSpace = vk::ColorSpaceKHR::eSrgbNonlinear,
};

static constexpr vk::Format G_BUFFER_ALBEDO_FORMAT = vk::Format::eR8G8B8A8Srgb;
static constexpr vk::Format G_BUFFER_NORMAL_FORMAT = vk::Format::eR16G16B16A16Sfloat;
static constexpr vk::Format G_BUFFER_DEPTH_FORMAT  = vk::Format::eD32Sfloat;
static constexpr vk::Format HDR_TARGET_FORMAT      = vk::Format::eR16G16B16A16Sfloat;

// Currently we assume only 1 glTF mesh instance in scene
static constexpr uint32_t INSTANCE_COUNT = 1;

static vk::raii::CommandPool createCommandPool(const Gpu &gpu)
{
  const vk::CommandPoolCreateInfo commandPoolCreateInfo{
      .flags            = vk::CommandPoolCreateFlagBits::eTransient,
      .queueFamilyIndex = gpu.getGraphicsQueueIndex(),
  };

  return gpu.getDevice().createCommandPool(commandPoolCreateInfo);
}

static vk::raii::CommandBuffer createCommandBuffer(const vk::raii::Device &device, const vk::CommandPool commandPool)
{
  const vk::CommandBufferAllocateInfo commandBufferAllocateInfo{
      .commandPool        = commandPool,
      .level              = vk::CommandBufferLevel::ePrimary,
      .commandBufferCount = 1,
  };

  return std::move(device.allocateCommandBuffers(commandBufferAllocateInfo).front());
}

static vk::raii::DescriptorSetLayout createDescriptorSetLayout(const vk::raii::Device &device)
{
  const std::array<vk::DescriptorSetLayoutBinding, 12> bindings{
      vk::DescriptorSetLayoutBinding{
          .binding         = 0,
          .descriptorType  = vk::DescriptorType::eUniformBuffer,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      // Only depth buffer (binding 3) is used in compute stage but we enable for all render targets so they can be written at once in recreateRenderTargets
      vk::DescriptorSetLayoutBinding{
          .binding         = 1,
          .descriptorType  = vk::DescriptorType::eSampledImage,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 2,
          .descriptorType  = vk::DescriptorType::eSampledImage,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 3,
          .descriptorType  = vk::DescriptorType::eSampledImage,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 4,
          .descriptorType  = vk::DescriptorType::eSampledImage,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 5,
          .descriptorType  = vk::DescriptorType::eAccelerationStructureKHR,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 6,
          .descriptorType  = vk::DescriptorType::eStorageBuffer,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 7,
          .descriptorType  = vk::DescriptorType::eStorageBuffer,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 8,
          .descriptorType  = vk::DescriptorType::eStorageBuffer,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 9,
          .descriptorType  = vk::DescriptorType::eStorageBuffer,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 10,
          .descriptorType  = vk::DescriptorType::eStorageBuffer,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 11,
          .descriptorType  = vk::DescriptorType::eStorageBuffer,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
  };

  const vk::DescriptorSetLayoutCreateInfo descriptorSetLayoutCreateInfo{
      .bindingCount = static_cast<uint32_t>(bindings.size()),
      .pBindings    = bindings.data(),
  };

  return device.createDescriptorSetLayout(descriptorSetLayoutCreateInfo);
}

static vk::raii::DescriptorPool createDescriptorPool(const vk::raii::Device &device)
{
  const std::array<vk::DescriptorPoolSize, 4> poolSizes{
      vk::DescriptorPoolSize{
          .type            = vk::DescriptorType::eUniformBuffer,
          .descriptorCount = 1,
      },
      vk::DescriptorPoolSize{
          .type            = vk::DescriptorType::eSampledImage,
          .descriptorCount = 4,
      },
      vk::DescriptorPoolSize{
          .type            = vk::DescriptorType::eAccelerationStructureKHR,
          .descriptorCount = 1,
      },
      vk::DescriptorPoolSize{
          .type            = vk::DescriptorType::eStorageBuffer,
          .descriptorCount = 6,
      },
  };

  const vk::DescriptorPoolCreateInfo descriptorPoolCreateInfo{
      .maxSets       = 1,
      .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
      .pPoolSizes    = poolSizes.data(),
  };

  return device.createDescriptorPool(descriptorPoolCreateInfo);
}

static vk::DescriptorSet allocateDescriptorSet(const vk::Device              device,
                                               const vk::DescriptorPool      descriptorPool,
                                               const vk::DescriptorSetLayout descriptorSetLayout)
{
  const vk::DescriptorSetAllocateInfo descriptorSetAllocateInfo{
      .descriptorPool     = descriptorPool,
      .descriptorSetCount = 1,
      .pSetLayouts        = &descriptorSetLayout,
  };

  return device.allocateDescriptorSets(descriptorSetAllocateInfo).front();
}

static vk::raii::PipelineLayout createPipelineLayout(const vk::raii::Device       &device,
                                                     const vk::DescriptorSetLayout assetDescriptorSetLayout,
                                                     const vk::DescriptorSetLayout descriptorSetLayout)
{
  const std::array<vk::DescriptorSetLayout, 2> setLayouts{assetDescriptorSetLayout, descriptorSetLayout};

  const vk::PushConstantRange pushConstantRange{
      .stageFlags = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      .size       = std::max(sizeof(Shader::GBufferDebugPushConstant), sizeof(Shader::RadianceCascadesPushConstant)),
  };

  const vk::PipelineLayoutCreateInfo pipelineLayoutCreateInfo{
      .setLayoutCount         = static_cast<uint32_t>(setLayouts.size()),
      .pSetLayouts            = setLayouts.data(),
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushConstantRange,
  };

  return device.createPipelineLayout(pipelineLayoutCreateInfo);
}

static std::string getShaderPath(const std::string &name)
{
  const char *const basePath = SDL_GetBasePath();
  if (!basePath)
  {
    throw std::runtime_error(std::string("SDL get base path failed: ") + SDL_GetError());
  }

  return std::string(basePath) + "shader/" + name + ".spv";
}

static vk::raii::ShaderModule createShaderModule(const vk::raii::Device &device, const std::string &path)
{
  size_t                                           codeSize;
  const std::unique_ptr<void, decltype(&SDL_free)> code(SDL_LoadFile(path.c_str(), &codeSize), SDL_free);
  if (!code)
  {
    throw std::runtime_error("SDL load file failed: " + path + ' ' + SDL_GetError());
  }

  const vk::ShaderModuleCreateInfo shaderModuleCreateInfo{
      .codeSize = codeSize,
      .pCode    = static_cast<const uint32_t *>(code.get()),
  };

  return device.createShaderModule(shaderModuleCreateInfo);
}

static vk::raii::Pipeline createGBufferPipeline(const vk::raii::Device &device, const vk::PipelineLayout pipelineLayout)
{
  const vk::raii::ShaderModule shaderModule = createShaderModule(device, getShaderPath("g_buffer"));

  const std::array<vk::PipelineShaderStageCreateInfo, 2> stages{
      vk::PipelineShaderStageCreateInfo{
          .stage  = vk::ShaderStageFlagBits::eVertex,
          .module = *shaderModule,
          .pName  = "vertexMain",
      },
      vk::PipelineShaderStageCreateInfo{
          .stage  = vk::ShaderStageFlagBits::eFragment,
          .module = *shaderModule,
          .pName  = "fragmentMain",
      },
  };

  const std::array<vk::VertexInputBindingDescription, 2> vertexBindingDescriptions{
      vk::VertexInputBindingDescription{
          .binding   = 0,
          .stride    = sizeof(glm::vec3),
          .inputRate = vk::VertexInputRate::eVertex,
      },
      vk::VertexInputBindingDescription{
          .binding   = 1,
          .stride    = sizeof(glm::vec3),
          .inputRate = vk::VertexInputRate::eVertex,
      },
  };

  const std::array<vk::VertexInputAttributeDescription, 2> vertexAttributeDescriptions{
      vk::VertexInputAttributeDescription{
          .location = 0,
          .binding  = 0,
          .format   = vk::Format::eR32G32B32Sfloat,
      },
      vk::VertexInputAttributeDescription{
          .location = 1,
          .binding  = 1,
          .format   = vk::Format::eR32G32B32Sfloat,
      },
  };

  const vk::PipelineVertexInputStateCreateInfo vertexInputState{
      .vertexBindingDescriptionCount   = static_cast<uint32_t>(vertexBindingDescriptions.size()),
      .pVertexBindingDescriptions      = vertexBindingDescriptions.data(),
      .vertexAttributeDescriptionCount = static_cast<uint32_t>(vertexAttributeDescriptions.size()),
      .pVertexAttributeDescriptions    = vertexAttributeDescriptions.data(),
  };

  const vk::PipelineInputAssemblyStateCreateInfo inputAssemblyState{
      .topology = vk::PrimitiveTopology::eTriangleList,
  };

  const vk::PipelineViewportStateCreateInfo viewportState{
      .viewportCount = 1,
      .scissorCount  = 1,
  };

  const vk::PipelineRasterizationStateCreateInfo rasterizationState{
      .polygonMode = vk::PolygonMode::eFill,
      .cullMode    = vk::CullModeFlagBits::eBack,
      .frontFace   = vk::FrontFace::eCounterClockwise,
      .lineWidth   = 1.0f,
  };

  const vk::PipelineMultisampleStateCreateInfo multisampleState{
      .rasterizationSamples = vk::SampleCountFlagBits::e1,
  };

  const vk::PipelineDepthStencilStateCreateInfo depthStencilState{
      .depthTestEnable  = true,
      .depthWriteEnable = true,
      .depthCompareOp   = vk::CompareOp::eLess,
  };

  const vk::PipelineColorBlendAttachmentState colorBlendAttachmentState{
      .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
  };

  const std::array<vk::PipelineColorBlendAttachmentState, 3> colorBlendAttachmentStates{
      colorBlendAttachmentState,
      colorBlendAttachmentState,
      colorBlendAttachmentState,
  };

  const vk::PipelineColorBlendStateCreateInfo colorBlendState{
      .attachmentCount = static_cast<uint32_t>(colorBlendAttachmentStates.size()),
      .pAttachments    = colorBlendAttachmentStates.data(),
  };

  const std::array<vk::DynamicState, 2> dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};

  const vk::PipelineDynamicStateCreateInfo dynamicState{
      .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
      .pDynamicStates    = dynamicStates.data(),
  };

  const std::array<vk::Format, 3> colorAttachmentFormats{
      G_BUFFER_ALBEDO_FORMAT,
      G_BUFFER_NORMAL_FORMAT,
      HDR_TARGET_FORMAT,
  };

  const vk::PipelineRenderingCreateInfo renderingCreateInfo{
      .colorAttachmentCount    = static_cast<uint32_t>(colorAttachmentFormats.size()),
      .pColorAttachmentFormats = colorAttachmentFormats.data(),
      .depthAttachmentFormat   = G_BUFFER_DEPTH_FORMAT,
  };

  const vk::GraphicsPipelineCreateInfo graphicsPipelineCreateInfo{
      .pNext               = &renderingCreateInfo,
      .stageCount          = static_cast<uint32_t>(stages.size()),
      .pStages             = stages.data(),
      .pVertexInputState   = &vertexInputState,
      .pInputAssemblyState = &inputAssemblyState,
      .pViewportState      = &viewportState,
      .pRasterizationState = &rasterizationState,
      .pMultisampleState   = &multisampleState,
      .pDepthStencilState  = &depthStencilState,
      .pColorBlendState    = &colorBlendState,
      .pDynamicState       = &dynamicState,
      .layout              = pipelineLayout,
  };

  return device.createGraphicsPipeline(nullptr, graphicsPipelineCreateInfo);
}

static vk::raii::Pipeline createGBufferDebugPipeline(const vk::raii::Device &device, const vk::PipelineLayout pipelineLayout)
{
  const vk::raii::ShaderModule shaderModule = createShaderModule(device, getShaderPath("g_buffer_debug"));

  const std::array<vk::PipelineShaderStageCreateInfo, 2> stages{
      vk::PipelineShaderStageCreateInfo{
          .stage  = vk::ShaderStageFlagBits::eVertex,
          .module = *shaderModule,
          .pName  = "vertexMain",
      },
      vk::PipelineShaderStageCreateInfo{
          .stage  = vk::ShaderStageFlagBits::eFragment,
          .module = *shaderModule,
          .pName  = "fragmentMain",
      },
  };

  const vk::PipelineVertexInputStateCreateInfo vertexInputState{};

  const vk::PipelineInputAssemblyStateCreateInfo inputAssemblyState{
      .topology = vk::PrimitiveTopology::eTriangleList,
  };

  const vk::PipelineViewportStateCreateInfo viewportState{
      .viewportCount = 1,
      .scissorCount  = 1,
  };

  const vk::PipelineRasterizationStateCreateInfo rasterizationState{
      .polygonMode = vk::PolygonMode::eFill,
      .cullMode    = vk::CullModeFlagBits::eNone,
      .frontFace   = vk::FrontFace::eCounterClockwise,
      .lineWidth   = 1.0f,
  };

  const vk::PipelineMultisampleStateCreateInfo multisampleState{
      .rasterizationSamples = vk::SampleCountFlagBits::e1,
  };

  const vk::PipelineColorBlendAttachmentState colorBlendAttachmentState{
      .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
  };

  const vk::PipelineColorBlendStateCreateInfo colorBlendState{
      .attachmentCount = 1,
      .pAttachments    = &colorBlendAttachmentState,
  };

  const std::array<vk::DynamicState, 2> dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};

  const vk::PipelineDynamicStateCreateInfo dynamicState{
      .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
      .pDynamicStates    = dynamicStates.data(),
  };

  const vk::PipelineRenderingCreateInfo renderingCreateInfo{
      .colorAttachmentCount    = 1,
      .pColorAttachmentFormats = &SWAPCHAIN_SURFACE_FORMAT.format,
  };

  const vk::GraphicsPipelineCreateInfo graphicsPipelineCreateInfo{
      .pNext               = &renderingCreateInfo,
      .stageCount          = static_cast<uint32_t>(stages.size()),
      .pStages             = stages.data(),
      .pVertexInputState   = &vertexInputState,
      .pInputAssemblyState = &inputAssemblyState,
      .pViewportState      = &viewportState,
      .pRasterizationState = &rasterizationState,
      .pMultisampleState   = &multisampleState,
      .pColorBlendState    = &colorBlendState,
      .pDynamicState       = &dynamicState,
      .layout              = pipelineLayout,
  };

  return device.createGraphicsPipeline(nullptr, graphicsPipelineCreateInfo);
}

static vk::raii::Pipeline createRadianceCascadesPipeline(const vk::raii::Device &device, const vk::PipelineLayout pipelineLayout, const char *const entryPointName)
{
  const vk::raii::ShaderModule shaderModule = createShaderModule(device, getShaderPath("radiance_cascades"));

  const vk::ComputePipelineCreateInfo computePipelineCreateInfo{
      .stage =
          vk::PipelineShaderStageCreateInfo{
              .stage  = vk::ShaderStageFlagBits::eCompute,
              .module = *shaderModule,
              .pName  = entryPointName,
          },
      .layout = pipelineLayout,
  };

  return device.createComputePipeline(nullptr, computePipelineCreateInfo);
}

static vk::raii::Pipeline createDeferredShadingPipeline(const vk::raii::Device &device, const vk::PipelineLayout pipelineLayout)
{
  const vk::raii::ShaderModule shaderModule = createShaderModule(device, getShaderPath("radiance_cascades"));

  const std::array<vk::PipelineShaderStageCreateInfo, 2> stages{
      vk::PipelineShaderStageCreateInfo{
          .stage  = vk::ShaderStageFlagBits::eVertex,
          .module = *shaderModule,
          .pName  = "deferredShadingVertexMain",
      },
      vk::PipelineShaderStageCreateInfo{
          .stage  = vk::ShaderStageFlagBits::eFragment,
          .module = *shaderModule,
          .pName  = "deferredShadingFragmentMain",
      },
  };

  const vk::PipelineVertexInputStateCreateInfo vertexInputState{};

  const vk::PipelineInputAssemblyStateCreateInfo inputAssemblyState{
      .topology = vk::PrimitiveTopology::eTriangleList,
  };

  const vk::PipelineViewportStateCreateInfo viewportState{
      .viewportCount = 1,
      .scissorCount  = 1,
  };

  const vk::PipelineRasterizationStateCreateInfo rasterizationState{
      .polygonMode = vk::PolygonMode::eFill,
      .cullMode    = vk::CullModeFlagBits::eNone,
      .frontFace   = vk::FrontFace::eCounterClockwise,
      .lineWidth   = 1.0f,
  };

  const vk::PipelineMultisampleStateCreateInfo multisampleState{
      .rasterizationSamples = vk::SampleCountFlagBits::e1,
  };

  const vk::PipelineColorBlendAttachmentState colorBlendAttachmentState{
      .blendEnable         = true,
      .srcColorBlendFactor = vk::BlendFactor::eOne,
      .dstColorBlendFactor = vk::BlendFactor::eOne,
      .colorBlendOp        = vk::BlendOp::eAdd,
      .srcAlphaBlendFactor = vk::BlendFactor::eZero,
      .dstAlphaBlendFactor = vk::BlendFactor::eOne,
      .alphaBlendOp        = vk::BlendOp::eAdd,
      .colorWriteMask      = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
  };

  const vk::PipelineColorBlendStateCreateInfo colorBlendState{
      .attachmentCount = 1,
      .pAttachments    = &colorBlendAttachmentState,
  };

  const std::array<vk::DynamicState, 2> dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};

  const vk::PipelineDynamicStateCreateInfo dynamicState{
      .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
      .pDynamicStates    = dynamicStates.data(),
  };

  const vk::PipelineRenderingCreateInfo renderingCreateInfo{
      .colorAttachmentCount    = 1,
      .pColorAttachmentFormats = &HDR_TARGET_FORMAT,
  };

  const vk::GraphicsPipelineCreateInfo graphicsPipelineCreateInfo{
      .pNext               = &renderingCreateInfo,
      .stageCount          = static_cast<uint32_t>(stages.size()),
      .pStages             = stages.data(),
      .pVertexInputState   = &vertexInputState,
      .pInputAssemblyState = &inputAssemblyState,
      .pViewportState      = &viewportState,
      .pRasterizationState = &rasterizationState,
      .pMultisampleState   = &multisampleState,
      .pColorBlendState    = &colorBlendState,
      .pDynamicState       = &dynamicState,
      .layout              = pipelineLayout,
  };

  return device.createGraphicsPipeline(nullptr, graphicsPipelineCreateInfo);
}

static vk::raii::Pipeline createTonemappingPipeline(const vk::raii::Device &device, const vk::PipelineLayout pipelineLayout)
{
  const vk::raii::ShaderModule shaderModule = createShaderModule(device, getShaderPath("tonemapping"));

  const std::array<vk::PipelineShaderStageCreateInfo, 2> stages{
      vk::PipelineShaderStageCreateInfo{
          .stage  = vk::ShaderStageFlagBits::eVertex,
          .module = *shaderModule,
          .pName  = "vertexMain",
      },
      vk::PipelineShaderStageCreateInfo{
          .stage  = vk::ShaderStageFlagBits::eFragment,
          .module = *shaderModule,
          .pName  = "fragmentMain",
      },
  };

  const vk::PipelineVertexInputStateCreateInfo vertexInputState{};

  const vk::PipelineInputAssemblyStateCreateInfo inputAssemblyState{
      .topology = vk::PrimitiveTopology::eTriangleList,
  };

  const vk::PipelineViewportStateCreateInfo viewportState{
      .viewportCount = 1,
      .scissorCount  = 1,
  };

  const vk::PipelineRasterizationStateCreateInfo rasterizationState{
      .polygonMode = vk::PolygonMode::eFill,
      .cullMode    = vk::CullModeFlagBits::eNone,
      .frontFace   = vk::FrontFace::eCounterClockwise,
      .lineWidth   = 1.0f,
  };

  const vk::PipelineMultisampleStateCreateInfo multisampleState{
      .rasterizationSamples = vk::SampleCountFlagBits::e1,
  };

  const vk::PipelineColorBlendAttachmentState colorBlendAttachmentState{
      .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
  };

  const vk::PipelineColorBlendStateCreateInfo colorBlendState{
      .attachmentCount = 1,
      .pAttachments    = &colorBlendAttachmentState,
  };

  const std::array<vk::DynamicState, 2> dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};

  const vk::PipelineDynamicStateCreateInfo dynamicState{
      .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
      .pDynamicStates    = dynamicStates.data(),
  };

  const vk::PipelineRenderingCreateInfo renderingCreateInfo{
      .colorAttachmentCount    = 1,
      .pColorAttachmentFormats = &SWAPCHAIN_SURFACE_FORMAT.format,
  };

  const vk::GraphicsPipelineCreateInfo graphicsPipelineCreateInfo{
      .pNext               = &renderingCreateInfo,
      .stageCount          = static_cast<uint32_t>(stages.size()),
      .pStages             = stages.data(),
      .pVertexInputState   = &vertexInputState,
      .pInputAssemblyState = &inputAssemblyState,
      .pViewportState      = &viewportState,
      .pRasterizationState = &rasterizationState,
      .pMultisampleState   = &multisampleState,
      .pColorBlendState    = &colorBlendState,
      .pDynamicState       = &dynamicState,
      .layout              = pipelineLayout,
  };

  return device.createGraphicsPipeline(nullptr, graphicsPipelineCreateInfo);
}

static vma::raii::Buffer createCameraBuffer(const vma::raii::Allocator &allocator)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = sizeof(Shader::Camera),
      .usage = vk::BufferUsageFlagBits::eUniformBuffer,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .flags = vma::AllocationCreateFlagBits::eHostAccessSequentialWrite,
      .usage = vma::MemoryUsage::eAuto,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

static vk::AccelerationStructureBuildSizesInfoKHR queryTlasBuildSizes(const vk::raii::Device &device)
{
  const vk::AccelerationStructureGeometryKHR geometry{
      .geometryType = vk::GeometryTypeKHR::eInstances,
      .geometry     = vk::AccelerationStructureGeometryInstancesDataKHR{},
  };

  const vk::AccelerationStructureBuildGeometryInfoKHR buildGeometryInfo{
      .type          = vk::AccelerationStructureTypeKHR::eTopLevel,
      .flags         = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
      .mode          = vk::BuildAccelerationStructureModeKHR::eBuild,
      .geometryCount = 1,
      .pGeometries   = &geometry,
  };

  return device.getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice, buildGeometryInfo, INSTANCE_COUNT);
}

static vma::raii::Buffer createTlasInstanceBuffer(const vma::raii::Allocator &allocator)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = sizeof(vk::AccelerationStructureInstanceKHR) * INSTANCE_COUNT,
      .usage = vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .flags = vma::AllocationCreateFlagBits::eHostAccessSequentialWrite,
      .usage = vma::MemoryUsage::eAuto,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

static vma::raii::Buffer createTlasBuffer(const vma::raii::Allocator &allocator, const vk::DeviceSize size)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = size,
      .usage = vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR | vk::BufferUsageFlagBits::eShaderDeviceAddress,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

static vma::raii::Buffer createTlasScratchBuffer(const Gpu &gpu, const vk::DeviceSize size)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = size,
      .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };

  return gpu.getAllocator().createBufferWithAlignment(bufferCreateInfo, allocationCreateInfo, gpu.getMinAccelerationStructureScratchOffsetAlignment());
}

static vk::raii::AccelerationStructureKHR createTlas(const vk::raii::Device &device, const vk::Buffer buffer, const vk::DeviceSize size)
{
  const vk::AccelerationStructureCreateInfoKHR accelerationStructureCreateInfo{
      .buffer = buffer,
      .size   = size,
      .type   = vk::AccelerationStructureTypeKHR::eTopLevel,
  };

  return device.createAccelerationStructureKHR(accelerationStructureCreateInfo);
}

static vma::raii::Buffer createRadianceCascadesHashTableBuffer(const vma::raii::Allocator &allocator)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = sizeof(Shader::ProbeHashEntry) * Shader::HASH_TABLE_CAPACITY,
      .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

static vma::raii::Buffer createRadianceCascadesProbeArrayBuffer(const vma::raii::Allocator &allocator)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = sizeof(uint64_t) * Shader::HASH_TABLE_CAPACITY,
      .usage = vk::BufferUsageFlagBits::eStorageBuffer,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

static vma::raii::Buffer createRadianceCascadesUpperProbeVisibilityMaskBuffer(const vma::raii::Allocator &allocator)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = sizeof(uint8_t) * Shader::HASH_TABLE_CAPACITY,
      .usage = vk::BufferUsageFlagBits::eStorageBuffer,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

static vma::raii::Buffer createRadianceCascadesCounterBuffer(const vma::raii::Allocator &allocator)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = sizeof(Shader::RadianceCascadesCounters),
      .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

static vma::raii::Buffer createRadianceCascadesDispatchCommandBuffer(const vma::raii::Allocator &allocator)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = sizeof(Shader::RadianceCascadesDispatchCommands),
      .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eTransferDst,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

static vma::raii::Buffer createRadianceCascadesRadianceBuffer(const vma::raii::Allocator &allocator)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = sizeof(uint16_t) * 4 * Shader::RADIANCE_CAPACITY,
      .usage = vk::BufferUsageFlagBits::eStorageBuffer,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

static vma::raii::Buffer createRadianceCascadesCounterReadbackBuffer(const vma::raii::Allocator &allocator)
{
  const vk::BufferCreateInfo bufferCreateInfo{
      .size  = sizeof(Shader::RadianceCascadesCounters),
      .usage = vk::BufferUsageFlagBits::eTransferDst,
  };

  const vma::AllocationCreateInfo allocationCreateInfo{
      .flags = vma::AllocationCreateFlagBits::eHostAccessRandom,
      .usage = vma::MemoryUsage::eAuto,
  };

  return allocator.createBuffer(bufferCreateInfo, allocationCreateInfo);
}

Renderer::Renderer(SDL_Window *const window, const Gpu &gpu, const AssetManager &assetManager)
    : window_(window),
      gpu_(gpu),
      assetManager_(assetManager),
      commandPool_(createCommandPool(gpu)),
      commandBuffer_(createCommandBuffer(gpu.getDevice(), *commandPool_)),
      fence_(gpu.getDevice().createFence(vk::FenceCreateInfo{.flags = vk::FenceCreateFlagBits::eSignaled})),
      acquireSemaphore_(gpu.getDevice().createSemaphore(vk::SemaphoreCreateInfo{})),
      descriptorSetLayout_(createDescriptorSetLayout(gpu.getDevice())),
      descriptorPool_(createDescriptorPool(gpu.getDevice())),
      descriptorSet_(allocateDescriptorSet(*gpu.getDevice(), *descriptorPool_, *descriptorSetLayout_)),
      pipelineLayout_(createPipelineLayout(gpu.getDevice(), assetManager.getDescriptorSetLayout(), *descriptorSetLayout_)),
      gBufferPipeline_(createGBufferPipeline(gpu.getDevice(), *pipelineLayout_)),
      gBufferDebugPipeline_(createGBufferDebugPipeline(gpu.getDevice(), *pipelineLayout_)),
      insertCascade0ProbesPipeline_(createRadianceCascadesPipeline(gpu.getDevice(), *pipelineLayout_, "insertCascade0Probes")),
      linkUpperCascadeProbesPipeline_(createRadianceCascadesPipeline(gpu.getDevice(), *pipelineLayout_, "linkUpperCascadeProbes")),
      traceProbeIntervalsPipeline_(createRadianceCascadesPipeline(gpu.getDevice(), *pipelineLayout_, "traceProbeIntervals")),
      deferredShadingPipeline_(createDeferredShadingPipeline(gpu.getDevice(), *pipelineLayout_)),
      tonemappingPipeline_(createTonemappingPipeline(gpu.getDevice(), *pipelineLayout_)),
      cameraBuffer_(createCameraBuffer(gpu.getAllocator())),
      tlasBuildSizes_(queryTlasBuildSizes(gpu.getDevice())),
      tlasInstanceBuffer_(createTlasInstanceBuffer(gpu.getAllocator())),
      tlasBuffer_(createTlasBuffer(gpu.getAllocator(), tlasBuildSizes_.accelerationStructureSize)),
      tlasScratchBuffer_(createTlasScratchBuffer(gpu, tlasBuildSizes_.buildScratchSize)),
      tlas_(createTlas(gpu.getDevice(), *tlasBuffer_, tlasBuildSizes_.accelerationStructureSize)),
      radianceCascadesHashTableBuffer_(createRadianceCascadesHashTableBuffer(gpu.getAllocator())),
      radianceCascadesProbeArrayBuffer_(createRadianceCascadesProbeArrayBuffer(gpu.getAllocator())),
      radianceCascadesUpperProbeVisibilityMaskBuffer_(createRadianceCascadesUpperProbeVisibilityMaskBuffer(gpu.getAllocator())),
      radianceCascadesCounterBuffer_(createRadianceCascadesCounterBuffer(gpu.getAllocator())),
      radianceCascadesDispatchCommandBuffer_(createRadianceCascadesDispatchCommandBuffer(gpu.getAllocator())),
      radianceCascadesRadianceBuffer_(createRadianceCascadesRadianceBuffer(gpu.getAllocator())),
      radianceCascadesCounterReadbackBuffer_(createRadianceCascadesCounterReadbackBuffer(gpu.getAllocator()))
{
  const vk::DescriptorBufferInfo cameraBufferInfo{
      .buffer = *cameraBuffer_,
      .range  = vk::WholeSize,
  };
  const vk::WriteDescriptorSet cameraWrite{
      .dstSet          = descriptorSet_,
      .dstBinding      = 0,
      .descriptorCount = 1,
      .descriptorType  = vk::DescriptorType::eUniformBuffer,
      .pBufferInfo     = &cameraBufferInfo,
  };
  gpu.getDevice().updateDescriptorSets(cameraWrite, nullptr);

  const vk::WriteDescriptorSetAccelerationStructureKHR tlasInfo{
      .accelerationStructureCount = 1,
      .pAccelerationStructures    = &*tlas_,
  };
  const vk::WriteDescriptorSet tlasWrite{
      .pNext           = &tlasInfo,
      .dstSet          = descriptorSet_,
      .dstBinding      = 5,
      .descriptorCount = 1,
      .descriptorType  = vk::DescriptorType::eAccelerationStructureKHR,
  };
  gpu.getDevice().updateDescriptorSets(tlasWrite, nullptr);

  const std::array<vk::DescriptorBufferInfo, 6> radianceCascadesBufferInfos{
      vk::DescriptorBufferInfo{
          .buffer = *radianceCascadesHashTableBuffer_,
          .range  = vk::WholeSize,
      },
      vk::DescriptorBufferInfo{
          .buffer = *radianceCascadesProbeArrayBuffer_,
          .range  = vk::WholeSize,
      },
      vk::DescriptorBufferInfo{
          .buffer = *radianceCascadesUpperProbeVisibilityMaskBuffer_,
          .range  = vk::WholeSize,
      },
      vk::DescriptorBufferInfo{
          .buffer = *radianceCascadesCounterBuffer_,
          .range  = vk::WholeSize,
      },
      vk::DescriptorBufferInfo{
          .buffer = *radianceCascadesDispatchCommandBuffer_,
          .range  = vk::WholeSize,
      },
      vk::DescriptorBufferInfo{
          .buffer = *radianceCascadesRadianceBuffer_,
          .range  = vk::WholeSize,
      },
  };
  const vk::WriteDescriptorSet radianceCascadesWrite{
      .dstSet          = descriptorSet_,
      .dstBinding      = 6,
      .descriptorCount = static_cast<uint32_t>(radianceCascadesBufferInfos.size()),
      .descriptorType  = vk::DescriptorType::eStorageBuffer,
      .pBufferInfo     = radianceCascadesBufferInfos.data(),
  };
  gpu.getDevice().updateDescriptorSets(radianceCascadesWrite, nullptr);

  recreateSwapchain();
  recreateRenderTargets();
}

Renderer::~Renderer() { gpu_.getDevice().waitIdle(); }

void Renderer::onResize() { isSwapchainOutdated_ = true; }

void Renderer::draw(const DrawInfo &drawInfo)
{
  const vk::Device device = *gpu_.getDevice();

  if (device.waitForFences(*fence_, true, UINT64_MAX) != vk::Result::eSuccess)
  {
    throw std::runtime_error("Wait for fence failed");
  }

  radianceCascadesCounterReadbackBuffer_.getAllocation().copyToMemory(0, &radianceCascadesCounters_, sizeof(Shader::RadianceCascadesCounters));

  if (isSwapchainOutdated_)
  {
    device.waitIdle();
    recreateSwapchain();
    recreateRenderTargets();
  }

  const auto [acquireResult, imageIndex] = swapchain_.acquireNextImage(UINT64_MAX, *acquireSemaphore_);
  if (acquireResult == vk::Result::eErrorOutOfDateKHR)
  {
    isSwapchainOutdated_ = true;
    return;
  }

  device.resetFences(*fence_);
  commandPool_.reset();

  const float aspectRatio      = static_cast<float>(swapchainExtent_.width) / static_cast<float>(swapchainExtent_.height);
  glm::mat4   projectionMatrix = glm::perspectiveRH_ZO(drawInfo.camera.fov, aspectRatio, drawInfo.camera.near, drawInfo.camera.far);
  // Vulkan is y down glm is y up, flipping also keeps counterclockwise winding
  projectionMatrix[1][1] *= -1.0f;

  const glm::mat4 viewMatrix = glm::mat4_cast(glm::conjugate(drawInfo.camera.rotation)) * glm::translate(glm::mat4(1.0f), -drawInfo.camera.position);

  const glm::mat4 viewProjectionMatrix = projectionMatrix * viewMatrix;

  const Shader::Camera shaderCamera{
      .viewProjectionMatrix        = viewProjectionMatrix,
      .inverseViewProjectionMatrix = glm::inverse(viewProjectionMatrix),
      .near                        = drawInfo.camera.near,
      .far                         = drawInfo.camera.far,
      .viewportWidth               = swapchainExtent_.width,
      .viewportHeight              = swapchainExtent_.height,
  };
  cameraBuffer_.getAllocation().copyFromMemory(&shaderCamera, 0, sizeof(Shader::Camera));

  // Hardcode identity transform
  const vk::AccelerationStructureInstanceKHR tlasInstance{
      .transform                      = std::bit_cast<vk::TransformMatrixKHR>(glm::mat3x4(1.0f)),
      .mask                           = 0xFF,
      .accelerationStructureReference = assetManager_.getBlasAddress(),
  };
  tlasInstanceBuffer_.getAllocation().copyFromMemory(&tlasInstance, 0, sizeof(vk::AccelerationStructureInstanceKHR) * INSTANCE_COUNT);

  const vk::Image swapchainImage = swapchainImages_[imageIndex];

  const vk::CommandBufferBeginInfo commandBufferBeginInfo{
      .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
  };
  commandBuffer_.begin(commandBufferBeginInfo);

  const vk::MemoryBarrier2 tlasBuildBarrier{
      .srcStageMask  = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR | vk::PipelineStageFlagBits2::eComputeShader,
      .srcAccessMask = vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
      .dstStageMask  = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
      .dstAccessMask = vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
  };
  const vk::DependencyInfo tlasBuildDependencyInfo{
      .memoryBarrierCount = 1,
      .pMemoryBarriers    = &tlasBuildBarrier,
  };
  commandBuffer_.pipelineBarrier2(tlasBuildDependencyInfo);

  const vk::AccelerationStructureGeometryKHR tlasGeometry{
      .geometryType = vk::GeometryTypeKHR::eInstances,
      .geometry =
          vk::AccelerationStructureGeometryInstancesDataKHR{
              .data = device.getBufferAddress(vk::BufferDeviceAddressInfo{.buffer = *tlasInstanceBuffer_}),
          },
  };
  const vk::AccelerationStructureBuildGeometryInfoKHR tlasBuildGeometryInfo{
      .type                     = vk::AccelerationStructureTypeKHR::eTopLevel,
      .flags                    = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
      .mode                     = vk::BuildAccelerationStructureModeKHR::eBuild,
      .dstAccelerationStructure = *tlas_,
      .geometryCount            = 1,
      .pGeometries              = &tlasGeometry,
      .scratchData              = device.getBufferAddress(vk::BufferDeviceAddressInfo{.buffer = *tlasScratchBuffer_}),
  };
  const vk::AccelerationStructureBuildRangeInfoKHR tlasBuildRangeInfo{
      .primitiveCount = INSTANCE_COUNT,
  };
  commandBuffer_.buildAccelerationStructuresKHR(tlasBuildGeometryInfo, &tlasBuildRangeInfo);

  const vk::MemoryBarrier2 tlasReadBarrier{
      .srcStageMask  = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
      .srcAccessMask = vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
      .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
      .dstAccessMask = vk::AccessFlagBits2::eAccelerationStructureReadKHR,
  };
  const vk::DependencyInfo tlasReadDependencyInfo{
      .memoryBarrierCount = 1,
      .pMemoryBarriers    = &tlasReadBarrier,
  };
  commandBuffer_.pipelineBarrier2(tlasReadDependencyInfo);

  const vk::MemoryBarrier2 radianceCascadesClearBarrier{
      .srcStageMask  = vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader |
                       vk::PipelineStageFlagBits2::eCopy,
      .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
      .dstStageMask  = vk::PipelineStageFlagBits2::eClear,
      .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
  };
  const vk::DependencyInfo radianceCascadesClearDependencyInfo{
      .memoryBarrierCount = 1,
      .pMemoryBarriers    = &radianceCascadesClearBarrier,
  };
  commandBuffer_.pipelineBarrier2(radianceCascadesClearDependencyInfo);

  commandBuffer_.fillBuffer(*radianceCascadesHashTableBuffer_, 0, vk::WholeSize, 0xFFFFFFFF);
  commandBuffer_.fillBuffer(*radianceCascadesCounterBuffer_, 0, vk::WholeSize, 0);

  Shader::RadianceCascadesDispatchCommands initialDispatchCommands{};
  for (uint32_t i = 0; i < Shader::MAX_CASCADE_COUNT; ++i)
  {
    initialDispatchCommands.linkUpperCascadeProbes[i] = Shader::DispatchIndirectCommand{.groupCountY = 1, .groupCountZ = 1};
    initialDispatchCommands.radianceInterval[i]       = Shader::DispatchIndirectCommand{.groupCountY = 1, .groupCountZ = 1};
  }
  commandBuffer_.updateBuffer<Shader::RadianceCascadesDispatchCommands>(*radianceCascadesDispatchCommandBuffer_, 0, initialDispatchCommands);

  const vk::MemoryBarrier2 radianceCascadesComputeBarrier{
      .srcStageMask  = vk::PipelineStageFlagBits2::eClear,
      .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
      .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
      .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
  };
  const vk::DependencyInfo radianceCascadesComputeDependencyInfo{
      .memoryBarrierCount = 1,
      .pMemoryBarriers    = &radianceCascadesComputeBarrier,
  };
  commandBuffer_.pipelineBarrier2(radianceCascadesComputeDependencyInfo);

  const vk::ImageSubresourceRange colorSubresourceRange{
      .aspectMask = vk::ImageAspectFlagBits::eColor,
      .levelCount = 1,
      .layerCount = 1,
  };
  const vk::ImageSubresourceRange depthSubresourceRange{
      .aspectMask = vk::ImageAspectFlagBits::eDepth,
      .levelCount = 1,
      .layerCount = 1,
  };

  const std::array<vk::ImageMemoryBarrier2, 5> renderTargetAttachmentBarriers{
      vk::ImageMemoryBarrier2{
          .srcStageMask     = vk::PipelineStageFlagBits2::eFragmentShader,
          .dstStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
          .dstAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
          .oldLayout        = vk::ImageLayout::eUndefined,
          .newLayout        = vk::ImageLayout::eColorAttachmentOptimal,
          .image            = *gBufferAlbedoImage_,
          .subresourceRange = colorSubresourceRange,
      },
      vk::ImageMemoryBarrier2{
          .srcStageMask     = vk::PipelineStageFlagBits2::eFragmentShader,
          .dstStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
          .dstAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
          .oldLayout        = vk::ImageLayout::eUndefined,
          .newLayout        = vk::ImageLayout::eColorAttachmentOptimal,
          .image            = *gBufferNormalImage_,
          .subresourceRange = colorSubresourceRange,
      },
      vk::ImageMemoryBarrier2{
          .srcStageMask     = vk::PipelineStageFlagBits2::eFragmentShader,
          .dstStageMask     = vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
          .dstAccessMask    = vk::AccessFlagBits2::eDepthStencilAttachmentRead | vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
          .oldLayout        = vk::ImageLayout::eUndefined,
          .newLayout        = vk::ImageLayout::eDepthAttachmentOptimal,
          .image            = *gBufferDepthImage_,
          .subresourceRange = depthSubresourceRange,
      },
      vk::ImageMemoryBarrier2{
          .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput | vk::PipelineStageFlagBits2::eFragmentShader,
          .srcAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
          .dstStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
          .dstAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
          .oldLayout        = vk::ImageLayout::eUndefined,
          .newLayout        = vk::ImageLayout::eColorAttachmentOptimal,
          .image            = *hdrTargetImage_,
          .subresourceRange = colorSubresourceRange,
      },
      vk::ImageMemoryBarrier2{
          .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
          .dstStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
          .dstAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
          .oldLayout        = vk::ImageLayout::eUndefined,
          .newLayout        = vk::ImageLayout::eColorAttachmentOptimal,
          .image            = swapchainImage,
          .subresourceRange = colorSubresourceRange,
      },
  };
  const vk::DependencyInfo renderTargetAttachmentDependencyInfo{
      .imageMemoryBarrierCount = static_cast<uint32_t>(renderTargetAttachmentBarriers.size()),
      .pImageMemoryBarriers    = renderTargetAttachmentBarriers.data(),
  };
  commandBuffer_.pipelineBarrier2(renderTargetAttachmentDependencyInfo);

  const std::array<vk::RenderingAttachmentInfo, 3> gBufferColorAttachments{
      vk::RenderingAttachmentInfo{
          .imageView   = *gBufferAlbedoImageView_,
          .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
          .loadOp      = vk::AttachmentLoadOp::eClear,
          .storeOp     = vk::AttachmentStoreOp::eStore,
          .clearValue  = vk::ClearColorValue(std::array{0.0f, 0.0f, 0.0f, 0.0f}),
      },
      vk::RenderingAttachmentInfo{
          .imageView   = *gBufferNormalImageView_,
          .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
          .loadOp      = vk::AttachmentLoadOp::eClear,
          .storeOp     = vk::AttachmentStoreOp::eStore,
          .clearValue  = vk::ClearColorValue(std::array{0.0f, 0.0f, 0.0f, 0.0f}),
      },
      vk::RenderingAttachmentInfo{
          .imageView   = *hdrTargetImageView_,
          .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
          .loadOp      = vk::AttachmentLoadOp::eClear,
          .storeOp     = vk::AttachmentStoreOp::eStore,
          .clearValue  = vk::ClearColorValue(std::array{0.0f, 0.0f, 0.0f, 0.0f}),
      },
  };
  const vk::RenderingAttachmentInfo gBufferDepthAttachment{
      .imageView   = *gBufferDepthImageView_,
      .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
      .loadOp      = vk::AttachmentLoadOp::eClear,
      .storeOp     = vk::AttachmentStoreOp::eStore,
      .clearValue  = vk::ClearDepthStencilValue{.depth = 1.0f},
  };
  const vk::RenderingInfo gBufferRenderingInfo{
      .renderArea           = vk::Rect2D{.extent = swapchainExtent_},
      .layerCount           = 1,
      .colorAttachmentCount = static_cast<uint32_t>(gBufferColorAttachments.size()),
      .pColorAttachments    = gBufferColorAttachments.data(),
      .pDepthAttachment     = &gBufferDepthAttachment,
  };
  commandBuffer_.beginRendering(gBufferRenderingInfo);

  const std::array<vk::DescriptorSet, 2> descriptorSets{assetManager_.getDescriptorSet(), descriptorSet_};
  const vk::Viewport                     viewport{
      .width    = static_cast<float>(swapchainExtent_.width),
      .height   = static_cast<float>(swapchainExtent_.height),
      .maxDepth = 1.0f,
  };
  const vk::Rect2D scissor{
      .extent = swapchainExtent_,
  };

  commandBuffer_.bindPipeline(vk::PipelineBindPoint::eGraphics, *gBufferPipeline_);
  commandBuffer_.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout_, 0, descriptorSets, nullptr);
  commandBuffer_.setViewport(0, viewport);
  commandBuffer_.setScissor(0, scissor);

  const std::array<vk::Buffer, 2>     vertexBuffers{assetManager_.getPositionBuffer(), assetManager_.getNormalBuffer()};
  const std::array<vk::DeviceSize, 2> vertexBufferOffsets{};
  commandBuffer_.bindVertexBuffers(0, vertexBuffers, vertexBufferOffsets);
  commandBuffer_.bindIndexBuffer(assetManager_.getIndexBuffer(), 0, vk::IndexType::eUint32);

  const auto primitives = assetManager_.getPrimitives();
  for (uint32_t i = 0; i < primitives.size(); ++i)
  {
    commandBuffer_.drawIndexed(primitives[i].indexCount, 1, primitives[i].firstIndex, primitives[i].vertexOffset, i);
  }

  commandBuffer_.endRendering();

  const std::array<vk::ImageMemoryBarrier2, 3> renderTargetReadBarriers{
      vk::ImageMemoryBarrier2{
          .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
          .srcAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
          .dstStageMask     = vk::PipelineStageFlagBits2::eFragmentShader,
          .dstAccessMask    = vk::AccessFlagBits2::eShaderSampledRead,
          .oldLayout        = vk::ImageLayout::eColorAttachmentOptimal,
          .newLayout        = vk::ImageLayout::eShaderReadOnlyOptimal,
          .image            = *gBufferAlbedoImage_,
          .subresourceRange = colorSubresourceRange,
      },
      vk::ImageMemoryBarrier2{
          .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
          .srcAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
          .dstStageMask     = vk::PipelineStageFlagBits2::eFragmentShader,
          .dstAccessMask    = vk::AccessFlagBits2::eShaderSampledRead,
          .oldLayout        = vk::ImageLayout::eColorAttachmentOptimal,
          .newLayout        = vk::ImageLayout::eShaderReadOnlyOptimal,
          .image            = *gBufferNormalImage_,
          .subresourceRange = colorSubresourceRange,
      },
      vk::ImageMemoryBarrier2{
          .srcStageMask     = vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
          .srcAccessMask    = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
          .dstStageMask     = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
          .dstAccessMask    = vk::AccessFlagBits2::eShaderSampledRead,
          .oldLayout        = vk::ImageLayout::eDepthAttachmentOptimal,
          .newLayout        = vk::ImageLayout::eShaderReadOnlyOptimal,
          .image            = *gBufferDepthImage_,
          .subresourceRange = depthSubresourceRange,
      },
  };
  const vk::DependencyInfo renderTargetReadDependencyInfo{
      .imageMemoryBarrierCount = static_cast<uint32_t>(renderTargetReadBarriers.size()),
      .pImageMemoryBarriers    = renderTargetReadBarriers.data(),
  };
  commandBuffer_.pipelineBarrier2(renderTargetReadDependencyInfo);

  Shader::RadianceCascadesPushConstant radianceCascadesPushConstant{
      .cascade0Spacing          = drawInfo.cascade0Spacing,
      .cascade0IntervalScale    = drawInfo.cascade0IntervalScale,
      .cascade0SubdivisionCount = drawInfo.cascade0SubdivisionCount,
  };

  commandBuffer_.bindPipeline(vk::PipelineBindPoint::eCompute, *insertCascade0ProbesPipeline_);
  commandBuffer_.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout_, 0, descriptorSets, nullptr);
  commandBuffer_.pushConstants<Shader::RadianceCascadesPushConstant>(*pipelineLayout_,
                                                                     vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
                                                                     0,
                                                                     radianceCascadesPushConstant);
  commandBuffer_.dispatch((swapchainExtent_.width + 7) / 8, (swapchainExtent_.height + 7) / 8, 1);

  const vk::MemoryBarrier2 radianceCascadesDispatchBarrier{
      .srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
      .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
      .dstStageMask  = vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eComputeShader,
      .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
  };
  const vk::DependencyInfo radianceCascadesDispatchDependencyInfo{
      .memoryBarrierCount = 1,
      .pMemoryBarriers    = &radianceCascadesDispatchBarrier,
  };

  commandBuffer_.bindPipeline(vk::PipelineBindPoint::eCompute, *linkUpperCascadeProbesPipeline_);
  for (uint32_t i = 1; i < drawInfo.cascadeCount; ++i)
  {
    commandBuffer_.pipelineBarrier2(radianceCascadesDispatchDependencyInfo);
    radianceCascadesPushConstant.cascadeIndex = i;
    commandBuffer_.pushConstants<Shader::RadianceCascadesPushConstant>(*pipelineLayout_,
                                                                       vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
                                                                       0,
                                                                       radianceCascadesPushConstant);
    commandBuffer_.dispatchIndirect(*radianceCascadesDispatchCommandBuffer_,
                                    offsetof(Shader::RadianceCascadesDispatchCommands, linkUpperCascadeProbes) +
                                        sizeof(Shader::DispatchIndirectCommand) * (i - 1));
  }

  commandBuffer_.bindPipeline(vk::PipelineBindPoint::eCompute, *traceProbeIntervalsPipeline_);
  for (uint32_t i = drawInfo.cascadeCount; i > 0; --i)
  {
    commandBuffer_.pipelineBarrier2(radianceCascadesDispatchDependencyInfo);
    radianceCascadesPushConstant.cascadeIndex = i - 1;
    commandBuffer_.pushConstants<Shader::RadianceCascadesPushConstant>(*pipelineLayout_,
                                                                       vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
                                                                       0,
                                                                       radianceCascadesPushConstant);
    commandBuffer_.dispatchIndirect(*radianceCascadesDispatchCommandBuffer_,
                                    offsetof(Shader::RadianceCascadesDispatchCommands, radianceInterval) +
                                        sizeof(Shader::DispatchIndirectCommand) * (i - 1));
  }

  const vk::MemoryBarrier2 radianceCascadesCounterCopyBarrier{
      .srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
      .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
      .dstStageMask  = vk::PipelineStageFlagBits2::eCopy,
      .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
  };
  const vk::DependencyInfo radianceCascadesCounterCopyDependencyInfo{
      .memoryBarrierCount = 1,
      .pMemoryBarriers    = &radianceCascadesCounterCopyBarrier,
  };
  commandBuffer_.pipelineBarrier2(radianceCascadesCounterCopyDependencyInfo);

  commandBuffer_.copyBuffer(*radianceCascadesCounterBuffer_,
                            *radianceCascadesCounterReadbackBuffer_,
                            vk::BufferCopy{.size = sizeof(Shader::RadianceCascadesCounters)});

  const vk::MemoryBarrier2 radianceCascadesCounterReadbackBarrier{
      .srcStageMask  = vk::PipelineStageFlagBits2::eCopy,
      .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
      .dstStageMask  = vk::PipelineStageFlagBits2::eHost,
      .dstAccessMask = vk::AccessFlagBits2::eHostRead,
  };
  const vk::DependencyInfo radianceCascadesCounterReadbackDependencyInfo{
      .memoryBarrierCount = 1,
      .pMemoryBarriers    = &radianceCascadesCounterReadbackBarrier,
  };
  commandBuffer_.pipelineBarrier2(radianceCascadesCounterReadbackDependencyInfo);

  if (!drawInfo.isGBufferDebugViewEnabled)
  {
    const vk::MemoryBarrier2 deferredShadingBarrier{
        .srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask  = vk::PipelineStageFlagBits2::eFragmentShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
    };
    const vk::ImageMemoryBarrier2 deferredShadingHdrTargetBarrier{
        .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
        .srcAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
        .dstStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
        .dstAccessMask    = vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite,
        .oldLayout        = vk::ImageLayout::eColorAttachmentOptimal,
        .newLayout        = vk::ImageLayout::eColorAttachmentOptimal,
        .image            = *hdrTargetImage_,
        .subresourceRange = colorSubresourceRange,
    };
    const vk::DependencyInfo deferredShadingDependencyInfo{
        .memoryBarrierCount      = 1,
        .pMemoryBarriers         = &deferredShadingBarrier,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers    = &deferredShadingHdrTargetBarrier,
    };
    commandBuffer_.pipelineBarrier2(deferredShadingDependencyInfo);

    const vk::RenderingAttachmentInfo hdrTargetAttachment{
        .imageView   = *hdrTargetImageView_,
        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .loadOp      = vk::AttachmentLoadOp::eLoad,
        .storeOp     = vk::AttachmentStoreOp::eStore,
    };
    const vk::RenderingInfo deferredShadingRenderingInfo{
        .renderArea           = vk::Rect2D{.extent = swapchainExtent_},
        .layerCount           = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments    = &hdrTargetAttachment,
    };
    commandBuffer_.beginRendering(deferredShadingRenderingInfo);

    commandBuffer_.bindPipeline(vk::PipelineBindPoint::eGraphics, *deferredShadingPipeline_);
    commandBuffer_.pushConstants<Shader::RadianceCascadesPushConstant>(*pipelineLayout_,
                                                                       vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
                                                                       0,
                                                                       radianceCascadesPushConstant);
    commandBuffer_.draw(3, 1, 0, 0);

    commandBuffer_.endRendering();

    const vk::ImageMemoryBarrier2 tonemappingBarrier{
        .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
        .srcAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
        .dstStageMask     = vk::PipelineStageFlagBits2::eFragmentShader,
        .dstAccessMask    = vk::AccessFlagBits2::eShaderSampledRead,
        .oldLayout        = vk::ImageLayout::eColorAttachmentOptimal,
        .newLayout        = vk::ImageLayout::eShaderReadOnlyOptimal,
        .image            = *hdrTargetImage_,
        .subresourceRange = colorSubresourceRange,
    };
    const vk::DependencyInfo tonemappingDependencyInfo{
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers    = &tonemappingBarrier,
    };
    commandBuffer_.pipelineBarrier2(tonemappingDependencyInfo);
  }

  const vk::RenderingAttachmentInfo swapchainSrgbAttachment{
      .imageView   = *swapchainSrgbImageViews_[imageIndex],
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp      = vk::AttachmentLoadOp::eDontCare,
      .storeOp     = vk::AttachmentStoreOp::eStore,
  };
  const vk::RenderingInfo swapchainSrgbRenderingInfo{
      .renderArea           = vk::Rect2D{.extent = swapchainExtent_},
      .layerCount           = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments    = &swapchainSrgbAttachment,
  };
  commandBuffer_.beginRendering(swapchainSrgbRenderingInfo);

  if (drawInfo.isGBufferDebugViewEnabled)
  {
    commandBuffer_.bindPipeline(vk::PipelineBindPoint::eGraphics, *gBufferDebugPipeline_);
    commandBuffer_.pushConstants<Shader::GBufferDebugPushConstant>(*pipelineLayout_,
                                                                   vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
                                                                   0,
                                                                   Shader::GBufferDebugPushConstant{.gBufferDebugView = drawInfo.gBufferDebugView});
  }
  else
  {
    commandBuffer_.bindPipeline(vk::PipelineBindPoint::eGraphics, *tonemappingPipeline_);
  }
  commandBuffer_.draw(3, 1, 0, 0);

  commandBuffer_.endRendering();

  const vk::ImageMemoryBarrier2 swapchainImGuiBarrier{
      .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      .srcAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
      .dstStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      .dstAccessMask    = vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite,
      .oldLayout        = vk::ImageLayout::eColorAttachmentOptimal,
      .newLayout        = vk::ImageLayout::eColorAttachmentOptimal,
      .image            = swapchainImage,
      .subresourceRange = colorSubresourceRange,
  };
  const vk::DependencyInfo swapchainImGuiDependencyInfo{
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers    = &swapchainImGuiBarrier,
  };
  commandBuffer_.pipelineBarrier2(swapchainImGuiDependencyInfo);

  const vk::RenderingAttachmentInfo swapchainUnormAttachment{
      .imageView   = *swapchainUnormImageViews_[imageIndex],
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp      = vk::AttachmentLoadOp::eLoad,
      .storeOp     = vk::AttachmentStoreOp::eStore,
  };
  const vk::RenderingInfo swapchainUnormRenderingInfo{
      .renderArea           = vk::Rect2D{.extent = swapchainExtent_},
      .layerCount           = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments    = &swapchainUnormAttachment,
  };
  commandBuffer_.beginRendering(swapchainUnormRenderingInfo);

  ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), *commandBuffer_);

  commandBuffer_.endRendering();

  const vk::ImageMemoryBarrier2 swapchainPresentBarrier{
      .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      .srcAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
      .dstStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      .oldLayout        = vk::ImageLayout::eColorAttachmentOptimal,
      .newLayout        = vk::ImageLayout::ePresentSrcKHR,
      .image            = swapchainImage,
      .subresourceRange = colorSubresourceRange,
  };
  const vk::DependencyInfo swapchainPresentDependencyInfo{
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers    = &swapchainPresentBarrier,
  };
  commandBuffer_.pipelineBarrier2(swapchainPresentDependencyInfo);

  commandBuffer_.end();

  const vk::SemaphoreSubmitInfo waitSemaphoreSubmitInfo{
      .semaphore = *acquireSemaphore_,
      .stageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
  };
  const vk::CommandBufferSubmitInfo commandBufferSubmitInfo{
      .commandBuffer = *commandBuffer_,
  };
  const vk::SemaphoreSubmitInfo signalSemaphoreSubmitInfo{
      .semaphore = *presentSemaphores_[imageIndex],
      .stageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
  };
  const vk::SubmitInfo2 submitInfo{
      .waitSemaphoreInfoCount   = 1,
      .pWaitSemaphoreInfos      = &waitSemaphoreSubmitInfo,
      .commandBufferInfoCount   = 1,
      .pCommandBufferInfos      = &commandBufferSubmitInfo,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos    = &signalSemaphoreSubmitInfo,
  };

  const vk::Queue graphicsQueue = gpu_.getGraphicsQueue();
  graphicsQueue.submit2(submitInfo, *fence_);

  const vk::PresentInfoKHR presentInfo{
      .waitSemaphoreCount = 1,
      .pWaitSemaphores    = &*presentSemaphores_[imageIndex],
      .swapchainCount     = 1,
      .pSwapchains        = &*swapchain_,
      .pImageIndices      = &imageIndex,
  };
  const vk::Result presentResult = graphicsQueue.presentKHR(presentInfo);

  if (acquireResult == vk::Result::eSuboptimalKHR || presentResult != vk::Result::eSuccess)
  {
    isSwapchainOutdated_ = true;
  }
}

const Shader::RadianceCascadesCounters &Renderer::getRadianceCascadesCounters() const { return radianceCascadesCounters_; }

void Renderer::recreateSwapchain()
{
  const auto &device = gpu_.getDevice();

  const auto surfaceCapabilities = gpu_.getPhysicalDevice().getSurfaceCapabilitiesKHR(gpu_.getSurface());

  // maxImageCount 0 means no upper limit
  const uint32_t maxImageCount = surfaceCapabilities.maxImageCount == 0 ? UINT32_MAX : surfaceCapabilities.maxImageCount;

  // currentExtent UINT32_MAX means the surface size is decided by the swapchain extent, mainly on Wayland
  if (surfaceCapabilities.currentExtent.width != UINT32_MAX)
  {
    swapchainExtent_ = surfaceCapabilities.currentExtent;
  }
  else
  {
    int width, height;
    if (!SDL_GetWindowSizeInPixels(window_, &width, &height))
    {
      throw std::runtime_error(std::string("SDL get window size in pixels failed: ") + SDL_GetError());
    }

    swapchainExtent_ = vk::Extent2D{
        .width  = std::clamp(static_cast<uint32_t>(width), surfaceCapabilities.minImageExtent.width, surfaceCapabilities.maxImageExtent.width),
        .height = std::clamp(static_cast<uint32_t>(height), surfaceCapabilities.minImageExtent.height, surfaceCapabilities.maxImageExtent.height),
    };
  }

  const std::array<vk::Format, 2> viewFormats{SWAPCHAIN_SURFACE_FORMAT.format, SWAPCHAIN_UNORM_FORMAT};

  const vk::ImageFormatListCreateInfo imageFormatListCreateInfo{
      .viewFormatCount = static_cast<uint32_t>(viewFormats.size()),
      .pViewFormats    = viewFormats.data(),
  };

  const vk::SwapchainCreateInfoKHR swapchainCreateInfo{
      .pNext            = &imageFormatListCreateInfo,
      .flags            = vk::SwapchainCreateFlagBitsKHR::eMutableFormat,
      .surface          = gpu_.getSurface(),
      .minImageCount    = std::clamp(SWAPCHAIN_IMAGE_COUNT, surfaceCapabilities.minImageCount, maxImageCount),
      .imageFormat      = SWAPCHAIN_SURFACE_FORMAT.format,
      .imageColorSpace  = SWAPCHAIN_SURFACE_FORMAT.colorSpace,
      .imageExtent      = swapchainExtent_,
      .imageArrayLayers = 1,
      .imageUsage       = vk::ImageUsageFlagBits::eColorAttachment,
      .preTransform     = surfaceCapabilities.currentTransform,
      .compositeAlpha   = vk::CompositeAlphaFlagBitsKHR::eOpaque,
      .presentMode      = vk::PresentModeKHR::eFifo,
      .clipped          = true,
      .oldSwapchain     = *swapchain_,
  };

  swapchainSrgbImageViews_.clear();
  swapchainUnormImageViews_.clear();
  presentSemaphores_.clear();
  swapchain_       = device.createSwapchainKHR(swapchainCreateInfo);
  swapchainImages_ = swapchain_.getImages();

  const vk::ImageSubresourceRange subresourceRange{
      .aspectMask = vk::ImageAspectFlagBits::eColor,
      .levelCount = 1,
      .layerCount = 1,
  };
  for (const vk::Image image : swapchainImages_)
  {
    const vk::ImageViewCreateInfo srgbImageViewCreateInfo{
        .image            = image,
        .viewType         = vk::ImageViewType::e2D,
        .format           = SWAPCHAIN_SURFACE_FORMAT.format,
        .subresourceRange = subresourceRange,
    };
    const vk::ImageViewCreateInfo unormImageViewCreateInfo{
        .image            = image,
        .viewType         = vk::ImageViewType::e2D,
        .format           = SWAPCHAIN_UNORM_FORMAT,
        .subresourceRange = subresourceRange,
    };
    swapchainSrgbImageViews_.emplace_back(device, srgbImageViewCreateInfo);
    swapchainUnormImageViews_.emplace_back(device, unormImageViewCreateInfo);
    presentSemaphores_.emplace_back(device, vk::SemaphoreCreateInfo{});
  }

  isSwapchainOutdated_ = false;
}

void Renderer::recreateRenderTargets()
{
  const auto &device    = gpu_.getDevice();
  const auto &allocator = gpu_.getAllocator();

  const vk::Extent3D extent{
      .width  = swapchainExtent_.width,
      .height = swapchainExtent_.height,
      .depth  = 1,
  };
  const vma::AllocationCreateInfo allocationCreateInfo{
      .flags = vma::AllocationCreateFlagBits::eDedicatedMemory,
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };
  const vk::ImageSubresourceRange colorSubresourceRange{
      .aspectMask = vk::ImageAspectFlagBits::eColor,
      .levelCount = 1,
      .layerCount = 1,
  };
  const vk::ImageSubresourceRange depthSubresourceRange{
      .aspectMask = vk::ImageAspectFlagBits::eDepth,
      .levelCount = 1,
      .layerCount = 1,
  };

  const vk::ImageCreateInfo gBufferAlbedoImageCreateInfo{
      .imageType   = vk::ImageType::e2D,
      .format      = G_BUFFER_ALBEDO_FORMAT,
      .extent      = extent,
      .mipLevels   = 1,
      .arrayLayers = 1,
      .samples     = vk::SampleCountFlagBits::e1,
      .tiling      = vk::ImageTiling::eOptimal,
      .usage       = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
  };
  gBufferAlbedoImage_ = allocator.createImage(gBufferAlbedoImageCreateInfo, allocationCreateInfo);

  const vk::ImageViewCreateInfo gBufferAlbedoImageViewCreateInfo{
      .image            = *gBufferAlbedoImage_,
      .viewType         = vk::ImageViewType::e2D,
      .format           = G_BUFFER_ALBEDO_FORMAT,
      .subresourceRange = colorSubresourceRange,
  };
  gBufferAlbedoImageView_ = device.createImageView(gBufferAlbedoImageViewCreateInfo);

  const vk::ImageCreateInfo gBufferNormalImageCreateInfo{
      .imageType   = vk::ImageType::e2D,
      .format      = G_BUFFER_NORMAL_FORMAT,
      .extent      = extent,
      .mipLevels   = 1,
      .arrayLayers = 1,
      .samples     = vk::SampleCountFlagBits::e1,
      .tiling      = vk::ImageTiling::eOptimal,
      .usage       = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
  };
  gBufferNormalImage_ = allocator.createImage(gBufferNormalImageCreateInfo, allocationCreateInfo);

  const vk::ImageViewCreateInfo gBufferNormalImageViewCreateInfo{
      .image            = *gBufferNormalImage_,
      .viewType         = vk::ImageViewType::e2D,
      .format           = G_BUFFER_NORMAL_FORMAT,
      .subresourceRange = colorSubresourceRange,
  };
  gBufferNormalImageView_ = device.createImageView(gBufferNormalImageViewCreateInfo);

  const vk::ImageCreateInfo gBufferDepthImageCreateInfo{
      .imageType   = vk::ImageType::e2D,
      .format      = G_BUFFER_DEPTH_FORMAT,
      .extent      = extent,
      .mipLevels   = 1,
      .arrayLayers = 1,
      .samples     = vk::SampleCountFlagBits::e1,
      .tiling      = vk::ImageTiling::eOptimal,
      .usage       = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
  };
  gBufferDepthImage_ = allocator.createImage(gBufferDepthImageCreateInfo, allocationCreateInfo);

  const vk::ImageViewCreateInfo gBufferDepthImageViewCreateInfo{
      .image            = *gBufferDepthImage_,
      .viewType         = vk::ImageViewType::e2D,
      .format           = G_BUFFER_DEPTH_FORMAT,
      .subresourceRange = depthSubresourceRange,
  };
  gBufferDepthImageView_ = device.createImageView(gBufferDepthImageViewCreateInfo);

  const vk::ImageCreateInfo hdrTargetImageCreateInfo{
      .imageType   = vk::ImageType::e2D,
      .format      = HDR_TARGET_FORMAT,
      .extent      = extent,
      .mipLevels   = 1,
      .arrayLayers = 1,
      .samples     = vk::SampleCountFlagBits::e1,
      .tiling      = vk::ImageTiling::eOptimal,
      .usage       = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
  };
  hdrTargetImage_ = allocator.createImage(hdrTargetImageCreateInfo, allocationCreateInfo);

  const vk::ImageViewCreateInfo hdrTargetImageViewCreateInfo{
      .image            = *hdrTargetImage_,
      .viewType         = vk::ImageViewType::e2D,
      .format           = HDR_TARGET_FORMAT,
      .subresourceRange = colorSubresourceRange,
  };
  hdrTargetImageView_ = device.createImageView(hdrTargetImageViewCreateInfo);

  const std::array<vk::DescriptorImageInfo, 4> imageInfos{
      vk::DescriptorImageInfo{
          .imageView   = *gBufferAlbedoImageView_,
          .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
      },
      vk::DescriptorImageInfo{
          .imageView   = *gBufferNormalImageView_,
          .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
      },
      vk::DescriptorImageInfo{
          .imageView   = *gBufferDepthImageView_,
          .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
      },
      vk::DescriptorImageInfo{
          .imageView   = *hdrTargetImageView_,
          .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
      },
  };
  const vk::WriteDescriptorSet imageWrite{
      .dstSet          = descriptorSet_,
      .dstBinding      = 1,
      .descriptorCount = static_cast<uint32_t>(imageInfos.size()),
      .descriptorType  = vk::DescriptorType::eSampledImage,
      .pImageInfo      = imageInfos.data(),
  };
  device.updateDescriptorSets(imageWrite, nullptr);
}
