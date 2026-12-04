#include "asset_manager.hpp"

#include "gpu.hpp"
#include "shader_shared.h"

#include <fastgltf/error.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/parser.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/ext/vector_float4.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <vk_mem_alloc_enums.hpp>
#include <vk_mem_alloc_raii.hpp>
#include <vk_mem_alloc_structs.hpp>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

static const fastgltf::Attribute &findAttribute(const std::filesystem::path &path,
                                                const fastgltf::Primitive   &primitive,
                                                const std::string_view       name)
{
  const auto attribute = primitive.findAttribute(name);
  if (attribute == primitive.attributes.end())
  {
    throw std::runtime_error(std::string(name) + " attribute not found: " + path.string());
  }
  return *attribute;
}

static vk::raii::DescriptorSetLayout createDescriptorSetLayout(const vk::raii::Device &device)
{
  const std::array<vk::DescriptorSetLayoutBinding, 2> bindings{
      vk::DescriptorSetLayoutBinding{
          .binding         = 0,
          .descriptorType  = vk::DescriptorType::eStorageBuffer,
          .descriptorCount = 1,
          .stageFlags      = vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute,
      },
      vk::DescriptorSetLayoutBinding{
          .binding         = 1,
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
  const vk::DescriptorPoolSize poolSize{
      .type            = vk::DescriptorType::eStorageBuffer,
      .descriptorCount = 2,
  };

  const vk::DescriptorPoolCreateInfo descriptorPoolCreateInfo{
      .maxSets       = 1,
      .poolSizeCount = 1,
      .pPoolSizes    = &poolSize,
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

AssetManager::AssetManager(const Gpu &gpu)
    : gpu_(gpu),
      descriptorSetLayout_(createDescriptorSetLayout(gpu.getDevice())),
      descriptorPool_(createDescriptorPool(gpu.getDevice())),
      descriptorSet_(allocateDescriptorSet(*gpu.getDevice(), *descriptorPool_, *descriptorSetLayout_))
{
}

vk::DescriptorSetLayout AssetManager::getDescriptorSetLayout() const { return *descriptorSetLayout_; }

vk::DescriptorSet AssetManager::getDescriptorSet() const { return descriptorSet_; }

vk::Buffer AssetManager::getIndexBuffer() const { return *indexBuffer_; }

vk::Buffer AssetManager::getPositionBuffer() const { return *positionBuffer_; }

vk::Buffer AssetManager::getNormalBuffer() const { return *normalBuffer_; }

std::span<const AssetManager::Primitive> AssetManager::getPrimitives() const { return primitives_; }

vk::DeviceAddress AssetManager::getBlasAddress() const { return blasAddress_; }

void AssetManager::uploadGltf(const std::filesystem::path &path)
{
  fastgltf::Parser parser(fastgltf::Extensions::KHR_materials_emissive_strength);
  auto             data = fastgltf::GltfDataBuffer::FromPath(path);
  if (data.error() != fastgltf::Error::None)
  {
    throw std::runtime_error("Read glTF failed: " + path.string() + ' ' + std::string(fastgltf::getErrorMessage(data.error())));
  }

  const auto asset = parser.loadGltf(data.get(), path.parent_path(), fastgltf::Options::LoadExternalBuffers);
  if (asset.error() != fastgltf::Error::None)
  {
    throw std::runtime_error("Load glTF failed: " + path.string() + ' ' + std::string(fastgltf::getErrorMessage(asset.error())));
  }

  if (asset->meshes.size() != 1)
  {
    throw std::runtime_error("Mesh count is not 1: " + path.string());
  }

  const auto &assetMesh = asset->meshes.front();

  size_t vertexCount = 0, indexCount = 0;
  for (const auto &primitive : assetMesh.primitives)
  {
    if (primitive.type != fastgltf::PrimitiveType::Triangles)
    {
      throw std::runtime_error("Primitive is not triangles: " + path.string());
    }
    if (!primitive.indicesAccessor.has_value())
    {
      throw std::runtime_error("Primitive has no indices: " + path.string());
    }
    if (!primitive.materialIndex.has_value())
    {
      throw std::runtime_error("Primitive has no material: " + path.string());
    }
    vertexCount += asset->accessors[findAttribute(path, primitive, "POSITION").accessorIndex].count;
    indexCount += asset->accessors[primitive.indicesAccessor.value()].count;
  }

  const vk::DeviceSize indexSize     = sizeof(uint32_t) * indexCount;
  const vk::DeviceSize positionSize  = sizeof(glm::vec3) * vertexCount;
  const vk::DeviceSize normalSize    = sizeof(glm::vec3) * vertexCount;
  const vk::DeviceSize materialSize  = sizeof(Shader::Material) * asset->materials.size();
  const vk::DeviceSize primitiveSize = sizeof(Shader::Primitive) * assetMesh.primitives.size();

  const auto &device    = gpu_.getDevice();
  const auto &allocator = gpu_.getAllocator();

  const vma::AllocationCreateInfo deviceAllocationCreateInfo{
      .usage = vma::MemoryUsage::eAutoPreferDevice,
  };

  const vk::BufferCreateInfo indexBufferCreateInfo{
      .size  = indexSize,
      .usage = vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eShaderDeviceAddress |
               vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
  };
  const vk::BufferCreateInfo positionBufferCreateInfo{
      .size  = positionSize,
      .usage = vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eShaderDeviceAddress |
               vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
  };
  const vk::BufferCreateInfo normalBufferCreateInfo{
      .size  = normalSize,
      .usage = vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eTransferDst,
  };
  const vk::BufferCreateInfo materialBufferCreateInfo{
      .size  = materialSize,
      .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
  };
  const vk::BufferCreateInfo primitiveBufferCreateInfo{
      .size  = primitiveSize,
      .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
  };
  vma::raii::Buffer      indexBuffer     = allocator.createBuffer(indexBufferCreateInfo, deviceAllocationCreateInfo);
  vma::raii::Buffer      positionBuffer  = allocator.createBuffer(positionBufferCreateInfo, deviceAllocationCreateInfo);
  vma::raii::Buffer      normalBuffer    = allocator.createBuffer(normalBufferCreateInfo, deviceAllocationCreateInfo);
  vma::raii::Buffer      materialBuffer  = allocator.createBuffer(materialBufferCreateInfo, deviceAllocationCreateInfo);
  vma::raii::Buffer      primitiveBuffer = allocator.createBuffer(primitiveBufferCreateInfo, deviceAllocationCreateInfo);
  std::vector<Primitive> primitives;

  const vk::DeviceAddress indexBufferAddress    = device.getBufferAddress(vk::BufferDeviceAddressInfo{.buffer = *indexBuffer});
  const vk::DeviceAddress positionBufferAddress = device.getBufferAddress(vk::BufferDeviceAddressInfo{.buffer = *positionBuffer});

  const vma::AllocationCreateInfo stagingAllocationCreateInfo{
      .flags = vma::AllocationCreateFlagBits::eHostAccessSequentialWrite | vma::AllocationCreateFlagBits::eMapped,
      .usage = vma::MemoryUsage::eAutoPreferHost,
  };

  const vk::BufferCreateInfo indexStagingBufferCreateInfo{
      .size  = indexSize,
      .usage = vk::BufferUsageFlagBits::eTransferSrc,
  };
  const vk::BufferCreateInfo positionStagingBufferCreateInfo{
      .size  = positionSize,
      .usage = vk::BufferUsageFlagBits::eTransferSrc,
  };
  const vk::BufferCreateInfo normalStagingBufferCreateInfo{
      .size  = normalSize,
      .usage = vk::BufferUsageFlagBits::eTransferSrc,
  };
  const vk::BufferCreateInfo materialStagingBufferCreateInfo{
      .size  = materialSize,
      .usage = vk::BufferUsageFlagBits::eTransferSrc,
  };
  const vk::BufferCreateInfo primitiveStagingBufferCreateInfo{
      .size  = primitiveSize,
      .usage = vk::BufferUsageFlagBits::eTransferSrc,
  };
  const vma::raii::Buffer indexStagingBuffer     = allocator.createBuffer(indexStagingBufferCreateInfo, stagingAllocationCreateInfo);
  const vma::raii::Buffer positionStagingBuffer  = allocator.createBuffer(positionStagingBufferCreateInfo, stagingAllocationCreateInfo);
  const vma::raii::Buffer normalStagingBuffer    = allocator.createBuffer(normalStagingBufferCreateInfo, stagingAllocationCreateInfo);
  const vma::raii::Buffer materialStagingBuffer  = allocator.createBuffer(materialStagingBufferCreateInfo, stagingAllocationCreateInfo);
  const vma::raii::Buffer primitiveStagingBuffer = allocator.createBuffer(primitiveStagingBufferCreateInfo, stagingAllocationCreateInfo);

  auto *const indexStagingMemory     = static_cast<uint32_t *>(indexStagingBuffer.getAllocation().getInfo().pMappedData);
  auto *const positionStagingMemory  = static_cast<glm::vec3 *>(positionStagingBuffer.getAllocation().getInfo().pMappedData);
  auto *const normalStagingMemory    = static_cast<glm::vec3 *>(normalStagingBuffer.getAllocation().getInfo().pMappedData);
  auto *const materialStagingMemory  = static_cast<Shader::Material *>(materialStagingBuffer.getAllocation().getInfo().pMappedData);
  auto *const primitiveStagingMemory = static_cast<Shader::Primitive *>(primitiveStagingBuffer.getAllocation().getInfo().pMappedData);

  std::vector<vk::AccelerationStructureGeometryKHR>       blasGeometries;
  std::vector<vk::AccelerationStructureBuildRangeInfoKHR> blasBuildRangeInfos;
  std::vector<uint32_t>                                   blasMaxPrimitiveCounts;

  uint32_t firstIndex   = 0;
  int32_t  vertexOffset = 0;
  for (size_t i = 0; i < assetMesh.primitives.size(); ++i)
  {
    const auto &primitive        = assetMesh.primitives[i];
    const auto &indexAccessor    = asset->accessors[primitive.indicesAccessor.value()];
    const auto &positionAccessor = asset->accessors[findAttribute(path, primitive, "POSITION").accessorIndex];
    const auto &normalAccessor   = asset->accessors[findAttribute(path, primitive, "NORMAL").accessorIndex];

    fastgltf::copyFromAccessor<uint32_t>(asset.get(), indexAccessor, indexStagingMemory + firstIndex);
    fastgltf::copyFromAccessor<glm::vec3>(asset.get(), positionAccessor, positionStagingMemory + vertexOffset);
    fastgltf::copyFromAccessor<glm::vec3>(asset.get(), normalAccessor, normalStagingMemory + vertexOffset);

    primitiveStagingMemory[i] = Shader::Primitive{
        .materialIndex = static_cast<uint32_t>(primitive.materialIndex.value()),
    };

    primitives.push_back(Primitive{
        .firstIndex   = firstIndex,
        .indexCount   = static_cast<uint32_t>(indexAccessor.count),
        .vertexOffset = vertexOffset,
    });

    const vk::AccelerationStructureGeometryTrianglesDataKHR blasTriangles{
        .vertexFormat = vk::Format::eR32G32B32Sfloat,
        .vertexData   = positionBufferAddress,
        .vertexStride = sizeof(glm::vec3),
        .maxVertex    = static_cast<uint32_t>(positionAccessor.count - 1),
        .indexType    = vk::IndexType::eUint32,
        .indexData    = indexBufferAddress,
    };
    blasGeometries.push_back(vk::AccelerationStructureGeometryKHR{
        .geometryType = vk::GeometryTypeKHR::eTriangles,
        .geometry     = blasTriangles,
        .flags        = vk::GeometryFlagBitsKHR::eOpaque,
    });
    blasBuildRangeInfos.push_back(vk::AccelerationStructureBuildRangeInfoKHR{
        .primitiveCount  = static_cast<uint32_t>(indexAccessor.count / 3),
        .primitiveOffset = static_cast<uint32_t>(sizeof(uint32_t) * firstIndex),
        .firstVertex     = static_cast<uint32_t>(vertexOffset),
    });
    blasMaxPrimitiveCounts.push_back(static_cast<uint32_t>(indexAccessor.count / 3));

    firstIndex += static_cast<uint32_t>(indexAccessor.count);
    vertexOffset += static_cast<int32_t>(positionAccessor.count);
  }

  for (size_t i = 0; i < asset->materials.size(); ++i)
  {
    const auto &material     = asset->materials[i];
    materialStagingMemory[i] = Shader::Material{
        .baseColorFactor = glm::make_vec4(material.pbrData.baseColorFactor.data()),
        .emissiveFactor  = glm::make_vec3(material.emissiveFactor.data()) * material.emissiveStrength,
    };
  }

  indexStagingBuffer.getAllocation().flush(0, vk::WholeSize);
  positionStagingBuffer.getAllocation().flush(0, vk::WholeSize);
  normalStagingBuffer.getAllocation().flush(0, vk::WholeSize);
  materialStagingBuffer.getAllocation().flush(0, vk::WholeSize);
  primitiveStagingBuffer.getAllocation().flush(0, vk::WholeSize);

  vk::AccelerationStructureBuildGeometryInfoKHR blasBuildGeometryInfo{
      .type          = vk::AccelerationStructureTypeKHR::eBottomLevel,
      .flags         = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
      .mode          = vk::BuildAccelerationStructureModeKHR::eBuild,
      .geometryCount = static_cast<uint32_t>(blasGeometries.size()),
      .pGeometries   = blasGeometries.data(),
  };
  const vk::AccelerationStructureBuildSizesInfoKHR blasBuildSizes = device.getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice,
                                                                                                                 blasBuildGeometryInfo,
                                                                                                                 blasMaxPrimitiveCounts);

  const vk::BufferCreateInfo blasBufferCreateInfo{
      .size  = blasBuildSizes.accelerationStructureSize,
      .usage = vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR | vk::BufferUsageFlagBits::eShaderDeviceAddress,
  };
  vma::raii::Buffer blasBuffer = allocator.createBuffer(blasBufferCreateInfo, deviceAllocationCreateInfo);

  const vk::AccelerationStructureCreateInfoKHR blasCreateInfo{
      .buffer = *blasBuffer,
      .size   = blasBuildSizes.accelerationStructureSize,
      .type   = vk::AccelerationStructureTypeKHR::eBottomLevel,
  };
  vk::raii::AccelerationStructureKHR blas        = device.createAccelerationStructureKHR(blasCreateInfo);
  const vk::DeviceAddress            blasAddress = device.getAccelerationStructureAddressKHR(vk::AccelerationStructureDeviceAddressInfoKHR{.accelerationStructure = *blas});

  const vk::BufferCreateInfo blasScratchBufferCreateInfo{
      .size  = blasBuildSizes.buildScratchSize,
      .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
  };
  const vma::raii::Buffer blasScratchBuffer = allocator.createBufferWithAlignment(blasScratchBufferCreateInfo,
                                                                                  deviceAllocationCreateInfo,
                                                                                  gpu_.getMinAccelerationStructureScratchOffsetAlignment());

  blasBuildGeometryInfo.dstAccelerationStructure = *blas;
  blasBuildGeometryInfo.scratchData              = device.getBufferAddress(vk::BufferDeviceAddressInfo{.buffer = *blasScratchBuffer});

  const vk::CommandPoolCreateInfo commandPoolCreateInfo{
      .flags            = vk::CommandPoolCreateFlagBits::eTransient,
      .queueFamilyIndex = gpu_.getGraphicsQueueIndex(),
  };
  const vk::raii::CommandPool commandPool = device.createCommandPool(commandPoolCreateInfo);

  const vk::CommandBufferAllocateInfo commandBufferAllocateInfo{
      .commandPool        = *commandPool,
      .level              = vk::CommandBufferLevel::ePrimary,
      .commandBufferCount = 1,
  };
  const vk::raii::CommandBuffer commandBuffer = std::move(device.allocateCommandBuffers(commandBufferAllocateInfo).front());

  const vk::CommandBufferBeginInfo commandBufferBeginInfo{
      .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
  };
  commandBuffer.begin(commandBufferBeginInfo);

  commandBuffer.copyBuffer(*indexStagingBuffer, *indexBuffer, vk::BufferCopy{.size = indexSize});
  commandBuffer.copyBuffer(*positionStagingBuffer, *positionBuffer, vk::BufferCopy{.size = positionSize});
  commandBuffer.copyBuffer(*normalStagingBuffer, *normalBuffer, vk::BufferCopy{.size = normalSize});
  commandBuffer.copyBuffer(*materialStagingBuffer, *materialBuffer, vk::BufferCopy{.size = materialSize});
  commandBuffer.copyBuffer(*primitiveStagingBuffer, *primitiveBuffer, vk::BufferCopy{.size = primitiveSize});

  const vk::MemoryBarrier2 memoryBarrier{
      .srcStageMask  = vk::PipelineStageFlagBits2::eCopy,
      .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
      .dstStageMask  = vk::PipelineStageFlagBits2::eIndexInput | vk::PipelineStageFlagBits2::eVertexAttributeInput | vk::PipelineStageFlagBits2::eFragmentShader |
                       vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
      .dstAccessMask = vk::AccessFlagBits2::eIndexRead | vk::AccessFlagBits2::eVertexAttributeRead | vk::AccessFlagBits2::eShaderRead,
  };
  const vk::DependencyInfo dependencyInfo{
      .memoryBarrierCount = 1,
      .pMemoryBarriers    = &memoryBarrier,
  };
  commandBuffer.pipelineBarrier2(dependencyInfo);

  commandBuffer.buildAccelerationStructuresKHR(blasBuildGeometryInfo, blasBuildRangeInfos.data());

  const vk::MemoryBarrier2 blasBarrier{
      .srcStageMask  = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
      .srcAccessMask = vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
      .dstStageMask  = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR | vk::PipelineStageFlagBits2::eComputeShader,
      .dstAccessMask = vk::AccessFlagBits2::eAccelerationStructureReadKHR,
  };
  const vk::DependencyInfo blasDependencyInfo{
      .memoryBarrierCount = 1,
      .pMemoryBarriers    = &blasBarrier,
  };
  commandBuffer.pipelineBarrier2(blasDependencyInfo);

  commandBuffer.end();

  const vk::CommandBufferSubmitInfo commandBufferSubmitInfo{
      .commandBuffer = *commandBuffer,
  };
  const vk::SubmitInfo2 submitInfo{
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos    = &commandBufferSubmitInfo,
  };

  const vk::Queue graphicsQueue = gpu_.getGraphicsQueue();
  graphicsQueue.submit2(submitInfo);
  graphicsQueue.waitIdle();

  indexBuffer_     = std::move(indexBuffer);
  positionBuffer_  = std::move(positionBuffer);
  normalBuffer_    = std::move(normalBuffer);
  materialBuffer_  = std::move(materialBuffer);
  primitiveBuffer_ = std::move(primitiveBuffer);
  primitives_      = std::move(primitives);
  blas_            = std::move(blas);
  blasBuffer_      = std::move(blasBuffer);
  blasAddress_     = blasAddress;

  const vk::DescriptorBufferInfo materialBufferInfo{
      .buffer = *materialBuffer_,
      .range  = vk::WholeSize,
  };
  const vk::DescriptorBufferInfo primitiveBufferInfo{
      .buffer = *primitiveBuffer_,
      .range  = vk::WholeSize,
  };
  const std::array<vk::WriteDescriptorSet, 2> descriptorWrites{
      vk::WriteDescriptorSet{
          .dstSet          = descriptorSet_,
          .dstBinding      = 0,
          .descriptorCount = 1,
          .descriptorType  = vk::DescriptorType::eStorageBuffer,
          .pBufferInfo     = &materialBufferInfo,
      },
      vk::WriteDescriptorSet{
          .dstSet          = descriptorSet_,
          .dstBinding      = 1,
          .descriptorCount = 1,
          .descriptorType  = vk::DescriptorType::eStorageBuffer,
          .pBufferInfo     = &primitiveBufferInfo,
      },
  };
  device.updateDescriptorSets(descriptorWrites, nullptr);
}
