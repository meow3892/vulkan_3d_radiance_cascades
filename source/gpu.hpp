#pragma once

#include <SDL3/SDL_video.h>
#include <vk_mem_alloc_raii.hpp>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <cstdint>

class Gpu
{
public:
  explicit Gpu(SDL_Window *const window);

  vk::Instance                getInstance() const;
  vk::PhysicalDevice          getPhysicalDevice() const;
  uint32_t                    getMinAccelerationStructureScratchOffsetAlignment() const;
  vk::SurfaceKHR              getSurface() const;
  uint32_t                    getGraphicsQueueIndex() const;
  const vk::raii::Device     &getDevice() const;
  vk::Queue                   getGraphicsQueue() const;
  const vma::raii::Allocator &getAllocator() const;

private:
  const vk::raii::Context        context_;
  const vk::raii::Instance       instance_;
  const vk::raii::PhysicalDevice physicalDevice_;
  const uint32_t                 minAccelerationStructureScratchOffsetAlignment_;
  const vk::raii::SurfaceKHR     surface_;
  const uint32_t                 graphicsQueueIndex_;
  const vk::raii::Device         device_;
  const vk::raii::Queue          graphicsQueue_;
  const vma::raii::Allocator     allocator_;
};
