#include "gpu.hpp"

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <stdexcept>

static vk::raii::Instance createInstance(const vk::raii::Context &context)
{
  const vk::ApplicationInfo applicationInfo{
      .apiVersion = vk::ApiVersion13,
  };

  const vk::InstanceCreateInfo instanceCreateInfo{
      .pApplicationInfo = &applicationInfo,
  };

  return context.createInstance(instanceCreateInfo);
}

static vk::raii::PhysicalDevice selectPhysicalDevice(const vk::raii::Instance &instance)
{
  const auto physicalDevices = instance.enumeratePhysicalDevices();

  for (const auto &physicalDevice : physicalDevices)
  {
    const auto properties = physicalDevice.getProperties();
    if (properties.apiVersion >= vk::ApiVersion13 && properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu)
    {
      return physicalDevice;
    }
  }

  throw std::runtime_error("No discrete GPU supports Vulkan 1.3");
}

Gpu::Gpu()
    : instance_(createInstance(context_)),
      physicalDevice_(selectPhysicalDevice(instance_))
{
}

vk::PhysicalDevice Gpu::getPhysicalDevice() const { return *physicalDevice_; }
