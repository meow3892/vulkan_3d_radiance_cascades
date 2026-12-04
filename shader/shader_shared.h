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
  float4x4 inverseViewProjectionMatrix;
  float    near;
  float    far;
  uint32_t viewportWidth;
  uint32_t viewportHeight;
};

enum class GBufferDebugView : uint32_t
{
  Albedo,
  Normal,
  Depth,
};

struct GBufferDebugPushConstant
{
  GBufferDebugView gBufferDebugView;
};

static const uint32_t MAX_CASCADE_COUNT   = 8;
static const uint32_t HASH_TABLE_CAPACITY = 1 << 22;
static const uint32_t RADIANCE_CAPACITY   = 1 << 26;

struct RadianceCascadesPushConstant
{
  float    cascade0Spacing;
  float    cascade0IntervalScale;
  uint32_t cascade0SubdivisionCount;
  uint32_t cascadeIndex;
};

struct ProbeHashEntry
{
  uint64_t key;
  uint32_t cascadeProbeIndex;
};

struct DispatchIndirectCommand
{
  uint32_t groupCountX;
  uint32_t groupCountY;
  uint32_t groupCountZ;
};

struct RadianceCascadesDispatchCommands
{
  DispatchIndirectCommand linkUpperCascadeProbes[MAX_CASCADE_COUNT];
  DispatchIndirectCommand radianceInterval[MAX_CASCADE_COUNT];
};

struct RadianceCascadesCounters
{
  uint32_t probeCounts[MAX_CASCADE_COUNT];
  uint32_t hashTableOverflowCount;
};
} // namespace Shader
