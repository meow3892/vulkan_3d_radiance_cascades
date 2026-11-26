#pragma once

// Copyright 2024 The Khronos Group Inc.
// Ported from github.com/KhronosGroup/ToneMapping under Apache 2.0

static const float startCompression = 0.8 - 0.04;
static const float desaturation     = 0.15;

float3 pbrNeutralTonemapping(float3 color)
{
  float x      = min(color.r, min(color.g, color.b));
  float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
  color -= offset;

  float peak = max(color.r, max(color.g, color.b));
  if (peak < startCompression)
  {
    return color;
  }
  float d       = 1.0 - startCompression;
  float newPeak = 1.0 - d * d / (peak + d - startCompression);
  color *= newPeak / peak;

  float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
  return lerp(color, float3(newPeak), g);
}
