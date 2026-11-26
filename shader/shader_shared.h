#pragma once

#ifdef __cplusplus
#include <glm/ext/matrix_float4x4.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/ext/vector_float4.hpp>

#include <cstdint>

using float3   = glm::vec3;
using float4   = glm::vec4;
using float4x4 = glm::mat4;
#endif

namespace Shader
{
struct Material
{
  float4 baseColorFactor;
  float3 emissiveFactor;
};

struct Primitive
{
  uint32_t materialIndex;
};

struct Camera
{
  float4x4 viewProjectionMatrix;
  float    near;
  float    far;
};

enum class GBufferDebugView : uint32_t
{
  Albedo,
  Normal,
  Depth,
};
} // namespace Shader
