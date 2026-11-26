#include "parameter_blocks.slang"

[shader("vertex")]
float4 vertexMain(uint32_t vertexIndex: SV_VulkanVertexID) : SV_Position
{
  float2 uv = float2((vertexIndex << 1) & 2, vertexIndex & 2);
  return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 fragmentMain(float4 fragmentPosition: SV_Position, uniform Shader::GBufferDebugView gBufferDebugView) : SV_Target
{
  uint32_t2 pixel = uint32_t2(fragmentPosition.xy);
  float     near  = renderer.camera.near;
  float     far   = renderer.camera.far;

  switch (gBufferDebugView)
  {
  case Shader::GBufferDebugView::Albedo:
    return float4(renderer.albedo[pixel].rgb, 1.0);
  case Shader::GBufferDebugView::Normal:
    return float4(renderer.normal[pixel].xyz * 0.5 + 0.5, 1.0);
  case Shader::GBufferDebugView::Depth:
    return float4(float3(near / (far - renderer.depth[pixel] * (far - near))), 1.0);
  }

  return float4(0.0, 0.0, 0.0, 1.0);
}
