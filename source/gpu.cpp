#include "gpu.hpp"

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_video.h>
#include <SDL3/SDL_vulkan.h>
#include <vk_mem_alloc_enums.hpp>
#include <vk_mem_alloc_raii.hpp>
#include <vk_mem_alloc_structs.hpp>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_core.h>
#include <vulkan/vulkan_raii.hpp>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

static vk::raii::Instance createInstance(const vk::raii::Context &context)
{
  const vk::ApplicationInfo applicationInfo{
      .apiVersion = vk::ApiVersion13,
  };

  uint32_t                 extensionCount = 0;
  const char *const *const extensions     = SDL_Vulkan_GetInstanceExtensions(&extensionCount);
  if (!extensions)
  {
    throw std::runtime_error(std::string("SDL get instance extensions failed: ") + SDL_GetError());
  }

  const vk::InstanceCreateInfo instanceCreateInfo{
      .pApplicationInfo        = &applicationInfo,
      .enabledExtensionCount   = extensionCount,
      .ppEnabledExtensionNames = extensions,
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

static uint32_t queryMinAccelerationStructureScratchOffsetAlignment(const vk::PhysicalDevice physicalDevice)
{
  const auto properties = physicalDevice.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceAccelerationStructurePropertiesKHR>();
  return properties.get<vk::PhysicalDeviceAccelerationStructurePropertiesKHR>().minAccelerationStructureScratchOffsetAlignment;
}

static vk::raii::SurfaceKHR createSurface(const vk::raii::Instance &instance, SDL_Window *const window)
{
  VkSurfaceKHR surface;
  if (!SDL_Vulkan_CreateSurface(window, *instance, nullptr, &surface))
  {
    throw std::runtime_error(std::string("SDL create surface failed: ") + SDL_GetError());
  }

  return vk::raii::SurfaceKHR(instance, surface);
}

static uint32_t findGraphicsQueueIndex(const vk::PhysicalDevice physicalDevice, const vk::SurfaceKHR surface)
{
  const auto queueFamilyProperties = physicalDevice.getQueueFamilyProperties();
  for (uint32_t i = 0; i < queueFamilyProperties.size(); ++i)
  {
    if ((queueFamilyProperties[i].queueFlags & vk::QueueFlagBits::eGraphics) && physicalDevice.getSurfaceSupportKHR(i, surface))
    {
      return i;
    }
  }

  throw std::runtime_error("Failed to find graphics queue with present support");
}

static vk::raii::Device createDevice(const vk::raii::PhysicalDevice &physicalDevice, const uint32_t graphicsQueueIndex)
{
  const float                     queuePriority = 1.0f;
  const vk::DeviceQueueCreateInfo deviceQueueCreateInfo{
      .queueFamilyIndex = graphicsQueueIndex,
      .queueCount       = 1,
      .pQueuePriorities = &queuePriority,
  };

  vk::PhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{
      .rayQuery = true,
  };

  vk::PhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructureFeatures{
      .pNext                 = &rayQueryFeatures,
      .accelerationStructure = true,
  };

  vk::PhysicalDeviceVulkan11Features vulkan11Features{
      .pNext                              = &accelerationStructureFeatures,
      .storageBuffer16BitAccess           = true,
      .uniformAndStorageBuffer16BitAccess = true,
  };

  vk::PhysicalDeviceVulkan12Features vulkan12Features{
      .pNext                             = &vulkan11Features,
      .storageBuffer8BitAccess           = true,
      .uniformAndStorageBuffer8BitAccess = true,
      .shaderBufferInt64Atomics          = true,
      .shaderFloat16                     = true,
      .shaderInt8                        = true,
      .scalarBlockLayout                 = true,
      .bufferDeviceAddress               = true,
  };

  const vk::PhysicalDeviceVulkan13Features vulkan13Features{
      .pNext            = &vulkan12Features,
      .synchronization2 = true,
      .dynamicRendering = true,
  };

  const vk::PhysicalDeviceFeatures features{
      .fragmentStoresAndAtomics = true,
      .shaderInt64              = true,
  };

  const std::array<const char *, 5> extensions{vk::KHRAccelerationStructureExtensionName,
                                               vk::KHRDeferredHostOperationsExtensionName,
                                               vk::KHRRayQueryExtensionName,
                                               vk::KHRSwapchainExtensionName,
                                               vk::KHRSwapchainMutableFormatExtensionName};

  const vk::DeviceCreateInfo deviceCreateInfo{
      .pNext                   = &vulkan13Features,
      .queueCreateInfoCount    = 1,
      .pQueueCreateInfos       = &deviceQueueCreateInfo,
      .enabledExtensionCount   = static_cast<uint32_t>(extensions.size()),
      .ppEnabledExtensionNames = extensions.data(),
      .pEnabledFeatures        = &features,
  };

  return physicalDevice.createDevice(deviceCreateInfo);
}

static vma::raii::Allocator createAllocator(const vk::raii::Instance &instance, const vk::PhysicalDevice physicalDevice, const vk::raii::Device &device)
{
  const vma::AllocatorCreateInfo allocatorCreateInfo{
      .flags            = vma::AllocatorCreateFlagBits::eBufferDeviceAddress,
      .physicalDevice   = physicalDevice,
      .vulkanApiVersion = vk::ApiVersion13,
  };

  return vma::raii::createAllocator(instance, device, allocatorCreateInfo);
}

Gpu::Gpu(SDL_Window *const window)
    : instance_(createInstance(context_)),
      physicalDevice_(selectPhysicalDevice(instance_)),
      minAccelerationStructureScratchOffsetAlignment_(queryMinAccelerationStructureScratchOffsetAlignment(*physicalDevice_)),
      surface_(createSurface(instance_, window)),
      graphicsQueueIndex_(findGraphicsQueueIndex(*physicalDevice_, *surface_)),
      device_(createDevice(physicalDevice_, graphicsQueueIndex_)),
      graphicsQueue_(device_.getQueue(graphicsQueueIndex_, 0)),
      allocator_(createAllocator(instance_, *physicalDevice_, device_))
{
}

vk::Instance Gpu::getInstance() const { return *instance_; }

vk::PhysicalDevice Gpu::getPhysicalDevice() const { return *physicalDevice_; }

uint32_t Gpu::getMinAccelerationStructureScratchOffsetAlignment() const { return minAccelerationStructureScratchOffsetAlignment_; }

vk::SurfaceKHR Gpu::getSurface() const { return *surface_; }

uint32_t Gpu::getGraphicsQueueIndex() const { return graphicsQueueIndex_; }

const vk::raii::Device &Gpu::getDevice() const { return device_; }

vk::Queue Gpu::getGraphicsQueue() const { return *graphicsQueue_; }

const vma::raii::Allocator &Gpu::getAllocator() const { return allocator_; }
