#include "parameter_blocks.slang"

struct VertexInput
{
  float3 position : POSITION;
  float3 normal : NORMAL;
};

struct VertexOutput
{
  float4                   clipPosition : SV_Position;
  float3                   normal : NORMAL;
  nointerpolation uint32_t primitiveIndex : PRIMITIVE_INDEX;
};

struct FragmentOutput
{
  float4 albedo : SV_Target0;
  float4 normal : SV_Target1;
  float4 hdrTarget : SV_Target2;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input, uint32_t primitiveIndex: SV_VulkanInstanceID)
{
  VertexOutput output;
  output.clipPosition   = mul(renderer.camera.viewProjectionMatrix, float4(input.position, 1.0));
  output.normal         = input.normal;
  output.primitiveIndex = primitiveIndex;
  return output;
}

[shader("fragment")]
FragmentOutput fragmentMain(VertexOutput input)
{
  Shader::Primitive primitive = asset.primitives[input.primitiveIndex];
  Shader::Material  material  = asset.materials[primitive.materialIndex];

  FragmentOutput output;
  output.albedo    = material.baseColorFactor;
  output.normal    = float4(normalize(input.normal), 0.0);
  output.hdrTarget = float4(material.emissiveFactor, 1.0);
  return output;
}
