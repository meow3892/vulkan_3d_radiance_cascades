#include "parameter_blocks.slang"
#include "tonemapping_pbr_neutral.slang"

[shader("vertex")]
float4 vertexMain(uint32_t vertexIndex: SV_VulkanVertexID) : SV_Position
{
  float2 uv = float2((vertexIndex << 1) & 2, vertexIndex & 2);
  return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 fragmentMain(float4 fragmentPosition: SV_Position) : SV_Target
{
  uint32_t2 pixel    = uint32_t2(fragmentPosition.xy);
  float3    hdrColor = renderer.hdrTarget[pixel].rgb;
  return float4(pbrNeutralTonemapping(hdrColor), 1.0);
}
