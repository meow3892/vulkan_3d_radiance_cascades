#pragma once

#include <SDL3/SDL_video.h>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <cstdint>

class Gpu
{
public:
  explicit Gpu(SDL_Window *const window);

  vk::PhysicalDevice      getPhysicalDevice() const;
  vk::SurfaceKHR          getSurface() const;
  uint32_t                getGraphicsQueueIndex() const;
  const vk::raii::Device &getDevice() const;
  vk::Queue               getGraphicsQueue() const;

private:
  const vk::raii::Context        context_;
  const vk::raii::Instance       instance_;
  const vk::raii::PhysicalDevice physicalDevice_;
  const vk::raii::SurfaceKHR     surface_;
  const uint32_t                 graphicsQueueIndex_;
  const vk::raii::Device         device_;
  const vk::raii::Queue          graphicsQueue_;
};
