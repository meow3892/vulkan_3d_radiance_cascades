#include "asset_manager.hpp"
#include "gpu.hpp"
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
#include <vulkan/vulkan.hpp>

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

    Renderer renderer(window.get(), gpu, assetManager);
    renderer.setCamera(Camera{
        .position = glm::vec3(0.0f, 0.0f, 8.0f),
        .rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
        .fov      = glm::radians(60.0f),
        .near     = 0.1f,
        .far      = 30.0f,
    });

    bool isRunning = true;
    while (isRunning)
    {
      SDL_Event event;
      while (SDL_PollEvent(&event))
      {
        if (event.type == SDL_EVENT_QUIT)
        {
          isRunning = false;
        }
        else if (event.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED)
        {
          renderer.onResize();
        }
        else if (event.type == SDL_EVENT_KEY_DOWN)
        {
          switch (event.key.key)
          {
          case SDLK_1:
            renderer.setGBufferDebugViewEnabled(false);
            break;
          case SDLK_2:
            renderer.setGBufferDebugViewEnabled(true);
            renderer.setGBufferDebugView(Shader::GBufferDebugView::Albedo);
            break;
          case SDLK_3:
            renderer.setGBufferDebugViewEnabled(true);
            renderer.setGBufferDebugView(Shader::GBufferDebugView::Normal);
            break;
          case SDLK_4:
            renderer.setGBufferDebugViewEnabled(true);
            renderer.setGBufferDebugView(Shader::GBufferDebugView::Depth);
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

      renderer.draw();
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
