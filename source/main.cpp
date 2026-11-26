#include "asset_manager.hpp"
#include "gpu.hpp"
#include "imgui_backend.hpp"
#include "renderer.hpp"
#include "shader_shared.h"

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_keycode.h>
#include <SDL3/SDL_video.h>
#include <glm/ext/quaternion_float.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/trigonometric.hpp>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>
#include <vulkan/vulkan.hpp>

#include <array>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

int main()
{
  int result = EXIT_SUCCESS;

  try
  {
    if (!SDL_Init(SDL_INIT_VIDEO))
    {
      throw std::runtime_error(std::string("SDL init failed: ") + SDL_GetError());
    }

    const std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window(SDL_CreateWindow("Vulkan 3D Radiance Cascades", 1920, 1080, SDL_WINDOW_RESIZABLE | SDL_WINDOW_VULKAN),
                                                                           SDL_DestroyWindow);
    if (!window)
    {
      throw std::runtime_error(std::string("SDL create window failed: ") + SDL_GetError());
    }

    const Gpu gpu(window.get());

    const auto physicalDeviceProperties = gpu.getPhysicalDevice().getProperties();
    std::cout << "Selected physical device: " << physicalDeviceProperties.deviceName.data() << '\n';

    const char *const basePath = SDL_GetBasePath();
    if (!basePath)
    {
      throw std::runtime_error(std::string("SDL get base path failed: ") + SDL_GetError());
    }
    const std::filesystem::path assetDirectory = std::filesystem::path(reinterpret_cast<const char8_t *>(basePath)) / "asset";

    AssetManager assetManager(gpu);
    assetManager.uploadGltf(assetDirectory / "Cornell Box" / "Cornell Box.gltf");

    // Declared before renderer so renderer destructor waits idle before ImGui_ImplVulkan_Shutdown destroys objects used by the last frame
    const ImGuiBackend imGuiBackend(window.get(), gpu, Renderer::SWAPCHAIN_UNORM_FORMAT);

    Renderer renderer(window.get(), gpu, assetManager);

    DrawInfo drawInfo{
        .camera =
            Camera{
                .position = glm::vec3(0.0f, 0.0f, 8.0f),
                .rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                .fov      = glm::radians(60.0f),
                .near     = 0.1f,
                .far      = 30.0f,
            },
        .isGBufferDebugViewEnabled = false,
        .gBufferDebugView          = Shader::GBufferDebugView::Albedo,
    };

    bool isRunning = true;
    while (isRunning)
    {
      SDL_Event event;
      while (SDL_PollEvent(&event))
      {
        ImGui_ImplSDL3_ProcessEvent(&event);

        if (event.type == SDL_EVENT_QUIT)
        {
          isRunning = false;
        }
        else if (event.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED)
        {
          renderer.onResize();
        }
        else if (event.type == SDL_EVENT_KEY_DOWN && !ImGui::GetIO().WantCaptureKeyboard)
        {
          switch (event.key.key)
          {
          case SDLK_1:
            drawInfo.isGBufferDebugViewEnabled = false;
            break;
          case SDLK_2:
            drawInfo.isGBufferDebugViewEnabled = true;
            drawInfo.gBufferDebugView          = Shader::GBufferDebugView::Albedo;
            break;
          case SDLK_3:
            drawInfo.isGBufferDebugViewEnabled = true;
            drawInfo.gBufferDebugView          = Shader::GBufferDebugView::Normal;
            break;
          case SDLK_4:
            drawInfo.isGBufferDebugViewEnabled = true;
            drawInfo.gBufferDebugView          = Shader::GBufferDebugView::Depth;
            break;
          }
        }
      }

      int width, height;
      if (!SDL_GetWindowSizeInPixels(window.get(), &width, &height))
      {
        throw std::runtime_error(std::string("SDL get window size in pixels failed: ") + SDL_GetError());
      }

      if ((SDL_GetWindowFlags(window.get()) & SDL_WINDOW_MINIMIZED) || width == 0 || height == 0)
      {
        if (!SDL_WaitEvent(nullptr))
        {
          throw std::runtime_error(std::string("SDL wait event failed: ") + SDL_GetError());
        }
        continue;
      }

      ImGui_ImplVulkan_NewFrame();
      ImGui_ImplSDL3_NewFrame();
      ImGui::NewFrame();

      ImGui::Begin("Debug");
      ImGui::Checkbox("Enable G-Buffer Debug View", &drawInfo.isGBufferDebugViewEnabled);
      if (drawInfo.isGBufferDebugViewEnabled)
      {
        constexpr std::array gBufferDebugViewNames{"Albedo", "Normal", "Depth"};

        int gBufferDebugViewIndex = static_cast<int>(drawInfo.gBufferDebugView);
        if (ImGui::Combo("G-Buffer Debug View", &gBufferDebugViewIndex, gBufferDebugViewNames.data(), static_cast<int>(gBufferDebugViewNames.size())))
        {
          drawInfo.gBufferDebugView = static_cast<Shader::GBufferDebugView>(gBufferDebugViewIndex);
        }
      }
      ImGui::End();

      ImGui::Render();

      renderer.draw(drawInfo);
    }
  }
  catch (const std::exception &exception)
  {
    std::cerr << exception.what() << '\n';
    result = EXIT_FAILURE;
  }

  SDL_Quit();
  return result;
}
