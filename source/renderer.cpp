#include "renderer.hpp"

#include "gpu.hpp"

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_video.h>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

// Latency is not the focus, aim for triple buffering
static constexpr uint32_t             SWAPCHAIN_IMAGE_COUNT = 3;
static constexpr vk::SurfaceFormatKHR SWAPCHAIN_SURFACE_FORMAT{
    .format     = vk::Format::eB8G8R8A8Srgb,
    .colorSpace = vk::ColorSpaceKHR::eSrgbNonlinear,
};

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

Renderer::Renderer(SDL_Window *const window, const Gpu &gpu)
    : window_(window),
      gpu_(gpu),
      commandPool_(createCommandPool(gpu)),
      commandBuffer_(createCommandBuffer(gpu.getDevice(), *commandPool_)),
      fence_(gpu.getDevice().createFence(vk::FenceCreateInfo{.flags = vk::FenceCreateFlagBits::eSignaled})),
      acquireSemaphore_(gpu.getDevice().createSemaphore(vk::SemaphoreCreateInfo{}))
{
  recreateSwapchain();
}

Renderer::~Renderer() { gpu_.getDevice().waitIdle(); }

void Renderer::onResize() { isSwapchainOutdated_ = true; }

void Renderer::draw()
{
  const vk::Device device = *gpu_.getDevice();

  if (device.waitForFences(*fence_, true, UINT64_MAX) != vk::Result::eSuccess)
  {
    throw std::runtime_error("Wait for fence failed");
  }

  if (isSwapchainOutdated_)
  {
    recreateSwapchain();
  }

  const auto [acquireResult, imageIndex] = swapchain_.acquireNextImage(UINT64_MAX, *acquireSemaphore_);
  if (acquireResult == vk::Result::eErrorOutOfDateKHR)
  {
    isSwapchainOutdated_ = true;
    return;
  }

  device.resetFences(*fence_);
  commandPool_.reset();

  const vk::Image swapchainImage = swapchainImages_[imageIndex];

  const vk::CommandBufferBeginInfo commandBufferBeginInfo{
      .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
  };
  commandBuffer_.begin(commandBufferBeginInfo);

  const vk::ImageSubresourceRange swapchainSubresourceRange{
      .aspectMask = vk::ImageAspectFlagBits::eColor,
      .levelCount = 1,
      .layerCount = 1,
  };
  const vk::ImageMemoryBarrier2 swapchainAttachmentBarrier{
      .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      .dstStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      .dstAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
      .oldLayout        = vk::ImageLayout::eUndefined,
      .newLayout        = vk::ImageLayout::eColorAttachmentOptimal,
      .image            = swapchainImage,
      .subresourceRange = swapchainSubresourceRange,
  };
  const vk::DependencyInfo swapchainAttachmentDependencyInfo{
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers    = &swapchainAttachmentBarrier,
  };
  commandBuffer_.pipelineBarrier2(swapchainAttachmentDependencyInfo);

  const vk::RenderingAttachmentInfo colorAttachment{
      .imageView   = *swapchainImageViews_[imageIndex],
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp      = vk::AttachmentLoadOp::eClear,
      .storeOp     = vk::AttachmentStoreOp::eStore,
      .clearValue  = vk::ClearColorValue(std::array{0.0f, 0.0f, 0.0f, 1.0f}),
  };
  const vk::RenderingInfo renderingInfo{
      .renderArea           = vk::Rect2D{.extent = swapchainExtent_},
      .layerCount           = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments    = &colorAttachment,
  };
  commandBuffer_.beginRendering(renderingInfo);
  commandBuffer_.endRendering();

  const vk::ImageMemoryBarrier2 swapchainPresentBarrier{
      .srcStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      .srcAccessMask    = vk::AccessFlagBits2::eColorAttachmentWrite,
      .dstStageMask     = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      .oldLayout        = vk::ImageLayout::eColorAttachmentOptimal,
      .newLayout        = vk::ImageLayout::ePresentSrcKHR,
      .image            = swapchainImage,
      .subresourceRange = swapchainSubresourceRange,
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

void Renderer::recreateSwapchain()
{
  const auto &device = gpu_.getDevice();

  device.waitIdle();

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

  const vk::SwapchainCreateInfoKHR swapchainCreateInfo{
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

  swapchainImageViews_.clear();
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
    const vk::ImageViewCreateInfo imageViewCreateInfo{
        .image            = image,
        .viewType         = vk::ImageViewType::e2D,
        .format           = SWAPCHAIN_SURFACE_FORMAT.format,
        .subresourceRange = subresourceRange,
    };
    swapchainImageViews_.emplace_back(device, imageViewCreateInfo);
    presentSemaphores_.emplace_back(device, vk::SemaphoreCreateInfo{});
  }

  isSwapchainOutdated_ = false;
}
