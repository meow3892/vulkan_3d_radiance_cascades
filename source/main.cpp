#include "gpu.hpp"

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

    const std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window(SDL_CreateWindow("Vulkan 3D Radiance Cascades", 1920, 1080, 0),
                                                                           SDL_DestroyWindow);
    if (!window)
    {
      throw std::runtime_error(std::string("SDL create window failed: ") + SDL_GetError());
    }

    const Gpu gpu;

    const auto physicalDeviceProperties = gpu.getPhysicalDevice().getProperties();
    std::cout << "Selected physical device: " << physicalDeviceProperties.deviceName.data() << '\n';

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
      }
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
