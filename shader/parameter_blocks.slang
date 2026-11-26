#pragma once

#include "shader_shared.h"

struct Asset
{
  StructuredBuffer<Shader::Material>  materials;
  StructuredBuffer<Shader::Primitive> primitives;
};

struct Renderer
{
  ConstantBuffer<Shader::Camera> camera;
  Texture2D<float4>              albedo;
  Texture2D<float4>              normal;
  Texture2D<float>               depth;
  Texture2D<float4>              hdrTarget;
};

ParameterBlock<Asset>    asset;
ParameterBlock<Renderer> renderer;
