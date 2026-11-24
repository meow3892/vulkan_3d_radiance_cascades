#include "gpu.hpp"
#include "renderer.hpp"

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_video.h>
#include <vulkan/vulkan.hpp>

#include <cstdlib>
#include <exception>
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

    Renderer renderer(window.get(), gpu);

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
