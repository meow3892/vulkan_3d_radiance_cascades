#pragma once

#include "shader_shared.h"

struct Asset
{
  StructuredBuffer<Shader::Material>  materials;
  StructuredBuffer<Shader::Primitive> primitives;
};

struct Renderer
{
  ConstantBuffer<Shader::Camera>                               camera;
  Texture2D<float4>                                            albedo;
  Texture2D<float4>                                            normal;
  Texture2D<float>                                             depth;
  Texture2D<float4>                                            hdrTarget;
  RaytracingAccelerationStructure                              tlas;
  RWStructuredBuffer<Shader::ProbeHashEntry>                   radianceCascadesHashTable;
  RWStructuredBuffer<uint64_t>                                 radianceCascadesProbeArray;
  RWStructuredBuffer<uint8_t>                                  radianceCascadesUpperProbeVisibilityMasks;
  RWStructuredBuffer<Shader::RadianceCascadesCounters>         radianceCascadesCounters;
  RWStructuredBuffer<Shader::RadianceCascadesDispatchCommands> radianceCascadesDispatchCommands;
  RWStructuredBuffer<half4>                                    radianceCascadesRadiance;
};

ParameterBlock<Asset>    asset;
ParameterBlock<Renderer> renderer;

// Push constants overlap at offset 0, Slang allows multiple blocks if each entry point uses at most one
[[vk::push_constant]]
Shader::GBufferDebugPushConstant gBufferDebugPushConstant;

[[vk::push_constant]]
Shader::RadianceCascadesPushConstant radianceCascadesPushConstant;
