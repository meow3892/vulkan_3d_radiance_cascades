#pragma once

#include "gpu.hpp"

#include <SDL3/SDL_video.h>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <vector>

class Renderer
{
public:
  Renderer(SDL_Window *const window, const Gpu &gpu);
  ~Renderer();

  void onResize();
  void draw();

private:
  SDL_Window *const window_;
  const Gpu        &gpu_;

  const vk::raii::CommandPool   commandPool_;
  const vk::raii::CommandBuffer commandBuffer_;
  const vk::raii::Fence         fence_;
  const vk::raii::Semaphore     acquireSemaphore_;

  vk::raii::SwapchainKHR           swapchain_{nullptr};
  vk::Extent2D                     swapchainExtent_;
  std::vector<vk::Image>           swapchainImages_;
  std::vector<vk::raii::ImageView> swapchainImageViews_;
  std::vector<vk::raii::Semaphore> presentSemaphores_;
  bool                             isSwapchainOutdated_ = false;

  void recreateSwapchain();
};
