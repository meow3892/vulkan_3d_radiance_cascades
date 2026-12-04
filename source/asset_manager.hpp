#pragma once

#include "gpu.hpp"

#include <vk_mem_alloc_raii.hpp>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

class AssetManager
{
public:
  struct Primitive
  {
    uint32_t firstIndex;
    uint32_t indexCount;
    int32_t  vertexOffset;
  };

  explicit AssetManager(const Gpu &gpu);

  vk::DescriptorSetLayout    getDescriptorSetLayout() const;
  vk::DescriptorSet          getDescriptorSet() const;
  vk::Buffer                 getIndexBuffer() const;
  vk::Buffer                 getPositionBuffer() const;
  vk::Buffer                 getNormalBuffer() const;
  std::span<const Primitive> getPrimitives() const;
  vk::DeviceAddress          getBlasAddress() const;

  void uploadGltf(const std::filesystem::path &path);

private:
  const Gpu                          &gpu_;
  const vk::raii::DescriptorSetLayout descriptorSetLayout_;
  const vk::raii::DescriptorPool      descriptorPool_;
  const vk::DescriptorSet             descriptorSet_;

  vma::raii::Buffer      indexBuffer_{nullptr};
  vma::raii::Buffer      positionBuffer_{nullptr};
  vma::raii::Buffer      normalBuffer_{nullptr};
  vma::raii::Buffer      materialBuffer_{nullptr};
  vma::raii::Buffer      primitiveBuffer_{nullptr};
  std::vector<Primitive> primitives_;

  vma::raii::Buffer                  blasBuffer_{nullptr};
  vk::raii::AccelerationStructureKHR blas_{nullptr};
  vk::DeviceAddress                  blasAddress_{};
};
