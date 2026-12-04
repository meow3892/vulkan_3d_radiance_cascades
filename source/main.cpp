#include "asset_manager.hpp"
#include "gpu.hpp"
#include "imgui_backend.hpp"
#include "renderer.hpp"
#include "shader_shared.h"

#include <SDL3/SDL_dialog.h>
#include <SDL3/SDL_error.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_keycode.h>
#include <SDL3/SDL_mouse.h>
#include <SDL3/SDL_scancode.h>
#include <SDL3/SDL_stdinc.h>
#include <SDL3/SDL_video.h>
#include <glm/ext/quaternion_float.hpp>
#include <glm/ext/quaternion_trigonometric.hpp>
#include <glm/ext/scalar_constants.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>
#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

static constexpr float CAMERA_MOVE_SPEED = 5.0f;
static constexpr float MAX_PITCH         = glm::radians(89.0f);
static constexpr float MOUSE_SENSITIVITY = glm::radians(0.022f);

static constexpr SDL_DialogFileFilter GLTF_FILE_FILTER{.name = "glTF", .pattern = "gltf"};

static void SDLCALL gltfFileDialogCallback(void *const userdata, const char *const *const filelist, const int filter)
{
  if (!filelist)
  {
    std::cerr << "SDL show open file dialog failed: " << SDL_GetError() << '\n';
    return;
  }
  // Empty file list means dialog was canceled
  if (!*filelist)
  {
    return;
  }

  SDL_Event event{.user = SDL_UserEvent{.type = SDL_EVENT_USER, .data1 = SDL_strdup(*filelist)}};
  if (!SDL_PushEvent(&event))
  {
    SDL_free(event.user.data1);
  }
}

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

    std::filesystem::path gltfPath = assetDirectory / "Cornell Box" / "Cornell Box.gltf";
    AssetManager          assetManager(gpu);
    assetManager.uploadGltf(gltfPath);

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

    float yaw = 0.0f, pitch = 0.0f;

    auto previousTime = std::chrono::steady_clock::now();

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
        else if (event.type == SDL_EVENT_USER)
        {
          const std::unique_ptr<char, decltype(&SDL_free)> gltfPathCopy(static_cast<char *>(event.user.data1), SDL_free);
          const std::filesystem::path                      selectedGltfPath(reinterpret_cast<const char8_t *>(gltfPathCopy.get()));
          try
          {
            assetManager.uploadGltf(selectedGltfPath);
            gltfPath = selectedGltfPath;
          }
          catch (const std::exception &exception)
          {
            std::cerr << exception.what() << '\n';
          }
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

      const auto  time      = std::chrono::steady_clock::now();
      const float deltaTime = std::chrono::duration<float>(time - previousTime).count();
      previousTime          = time;

      float                      mouseDeltaX = 0.0f, mouseDeltaY = 0.0f;
      const SDL_MouseButtonFlags mouseButtons = SDL_GetRelativeMouseState(&mouseDeltaX, &mouseDeltaY);

      const bool isCameraActive = mouseButtons & SDL_BUTTON_RMASK;
      if (!SDL_SetWindowRelativeMouseMode(window.get(), isCameraActive))
      {
        throw std::runtime_error(std::string("SDL set window relative mouse mode failed: ") + SDL_GetError());
      }

      if (isCameraActive)
      {
        yaw   = std::remainder(yaw - mouseDeltaX * MOUSE_SENSITIVITY, 2.0f * glm::pi<float>());
        pitch = std::clamp(pitch - mouseDeltaY * MOUSE_SENSITIVITY, -MAX_PITCH, MAX_PITCH);

        const glm::vec3 forward(-std::sin(yaw), 0.0f, -std::cos(yaw));
        const glm::vec3 right(std::cos(yaw), 0.0f, -std::sin(yaw));
        const glm::vec3 up(0.0f, 1.0f, 0.0f);

        const bool *const keyboardState = SDL_GetKeyboardState(nullptr);

        glm::vec3 moveDirection(0.0f);
        if (keyboardState[SDL_SCANCODE_W])
        {
          moveDirection += forward;
        }
        if (keyboardState[SDL_SCANCODE_S])
        {
          moveDirection -= forward;
        }
        if (keyboardState[SDL_SCANCODE_D])
        {
          moveDirection += right;
        }
        if (keyboardState[SDL_SCANCODE_A])
        {
          moveDirection -= right;
        }
        if (keyboardState[SDL_SCANCODE_SPACE])
        {
          moveDirection += up;
        }
        if (keyboardState[SDL_SCANCODE_LCTRL])
        {
          moveDirection -= up;
        }

        if (moveDirection != glm::vec3(0.0f))
        {
          drawInfo.camera.position += glm::normalize(moveDirection) * CAMERA_MOVE_SPEED * deltaTime;
        }
      }

      ImGui_ImplVulkan_NewFrame();
      ImGui_ImplSDL3_NewFrame();
      ImGui::NewFrame();

      ImGui::Begin("Debug");
      ImGui::AlignTextToFramePadding();
      ImGui::TextUnformatted(reinterpret_cast<const char *>(gltfPath.filename().u8string().c_str()));
      ImGui::SetItemTooltip("%s", reinterpret_cast<const char *>(gltfPath.u8string().c_str()));
      ImGui::SameLine();
      if (ImGui::Button("Browse"))
      {
        SDL_ShowOpenFileDialog(gltfFileDialogCallback, nullptr, window.get(), &GLTF_FILE_FILTER, 1, nullptr, false);
      }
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
      ImGui::DragFloat3("Camera Position", &drawInfo.camera.position.x, 0.01f, 0.0f, 0.0f, "%.2f");
      ImGui::SliderAngle("Camera Yaw", &yaw, -180.0f, 180.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
      ImGui::SliderAngle("Camera Pitch", &pitch, -glm::degrees(MAX_PITCH), glm::degrees(MAX_PITCH), "%.2f", ImGuiSliderFlags_AlwaysClamp);
      ImGui::End();

      ImGui::Render();

      drawInfo.camera.rotation = glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f)) * glm::angleAxis(pitch, glm::vec3(1.0f, 0.0f, 0.0f));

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
