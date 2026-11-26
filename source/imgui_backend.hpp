#pragma once

#include "gpu.hpp"

#include <SDL3/SDL_video.h>
#include <vulkan/vulkan.hpp>

class ImGuiBackend
{
public:
  ImGuiBackend(SDL_Window *const window, const Gpu &gpu, const vk::Format colorFormat);
  ~ImGuiBackend();

  ImGuiBackend(const ImGuiBackend &)            = delete;
  ImGuiBackend &operator=(const ImGuiBackend &) = delete;
};
