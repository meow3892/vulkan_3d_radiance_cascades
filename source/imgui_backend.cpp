#include "imgui_backend.hpp"

#include "gpu.hpp"

#include <SDL3/SDL_video.h>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>
#include <vulkan/vulkan.hpp>

ImGuiBackend::ImGuiBackend(SDL_Window *const window, const Gpu &gpu, const vk::Format colorFormat)
{
  ImGui::CreateContext();
  ImGui_ImplSDL3_InitForVulkan(window);

  // ImageCount sizes ImGui's frames in flight resource ring, MinImageCount is only used by docking branch viewports, useless here
  // ImGui asserts ImageCount >= MinImageCount >= 2
  // Renderer has 1 frame in flight so we use the minimum 2 for both
  ImGui_ImplVulkan_InitInfo initInfo{
      .ApiVersion         = vk::ApiVersion13,
      .Instance           = gpu.getInstance(),
      .PhysicalDevice     = gpu.getPhysicalDevice(),
      .Device             = *gpu.getDevice(),
      .QueueFamily        = gpu.getGraphicsQueueIndex(),
      .Queue              = gpu.getGraphicsQueue(),
      .DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE,
      .MinImageCount      = 2,
      .ImageCount         = 2,
      .PipelineInfoMain =
          ImGui_ImplVulkan_PipelineInfo{
              .PipelineRenderingCreateInfo =
                  vk::PipelineRenderingCreateInfo{
                      .colorAttachmentCount    = 1,
                      .pColorAttachmentFormats = &colorFormat,
                  },
          },
      .UseDynamicRendering = true,
  };
  ImGui_ImplVulkan_Init(&initInfo);
}

ImGuiBackend::~ImGuiBackend()
{
  ImGui_ImplVulkan_Shutdown();
  ImGui_ImplSDL3_Shutdown();
  ImGui::DestroyContext();
}
