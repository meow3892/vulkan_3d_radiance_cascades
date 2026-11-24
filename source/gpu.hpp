#pragma once

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

class Gpu
{
public:
  Gpu();

  vk::PhysicalDevice getPhysicalDevice() const;

private:
  const vk::raii::Context        context_;
  const vk::raii::Instance       instance_;
  const vk::raii::PhysicalDevice physicalDevice_;
};
