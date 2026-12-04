#include "pipeline_layout.slang"

static const float PI = 3.1415926535;

// 64bit key, 20bit per axis, 4bit for cascades we have MAX_CASCADE_COUNT = 8 thats only 3bit index
static const uint32_t GRID_INDEX_BITS   = 20;
static const uint32_t GRID_INDEX_MASK   = (1 << GRID_INDEX_BITS) - 1;
static const int32_t  GRID_INDEX_OFFSET = 1 << (GRID_INDEX_BITS - 1);

static const uint64_t EMPTY_KEY                   = 0xFFFFFFFFFFFFFFFFull;
static const uint32_t MAX_SEARCH_STEPS            = 64;
static const uint32_t INVALID_CASCADE_PROBE_INDEX = 0xFFFFFFFF;

// We use alpha as transmittance in [0, 1], negative alpha marks an invalid interval
static const float4 INVALID_RADIANCE_INTERVAL = float4(0.0, 0.0, 0.0, -1.0);

uint64_t packProbeKey(int32_t3 probeGridIndex, uint32_t cascadeIndex)
{
  uint32_t3 unsignedGridIndex  = uint32_t3(probeGridIndex + GRID_INDEX_OFFSET) & GRID_INDEX_MASK;
  uint64_t  packedX            = uint64_t(unsignedGridIndex.x);
  uint64_t  packedY            = uint64_t(unsignedGridIndex.y) << GRID_INDEX_BITS;
  uint64_t  packedZ            = uint64_t(unsignedGridIndex.z) << (GRID_INDEX_BITS * 2);
  uint64_t  packedCascadeIndex = uint64_t(cascadeIndex) << (GRID_INDEX_BITS * 3);
  uint64_t  key                = packedX | packedY | packedZ | packedCascadeIndex;
  return key;
}

int32_t3 unpackProbeGridIndex(uint64_t key)
{
  uint32_t unsignedX      = uint32_t(key) & GRID_INDEX_MASK;
  uint32_t unsignedY      = uint32_t(key >> GRID_INDEX_BITS) & GRID_INDEX_MASK;
  uint32_t unsignedZ      = uint32_t(key >> (GRID_INDEX_BITS * 2)) & GRID_INDEX_MASK;
  int32_t3 probeGridIndex = int32_t3(unsignedX, unsignedY, unsignedZ) - GRID_INDEX_OFFSET;
  return probeGridIndex;
}

// Copyright 2012-2023 Yann Collet
// Ported from github.com/Cyan4973/xxHash under BSD 2-Clause
uint32_t xxhash32(uint64_t key)
{
  uint32_t h32 = 0x165667b1u + 8u;
  h32 += uint32_t(key) * 0xc2b2ae3du;
  h32 = ((h32 << 17) | (h32 >> 15)) * 0x27d4eb2fu;
  h32 += uint32_t(key >> 32) * 0xc2b2ae3du;
  h32 = ((h32 << 17) | (h32 >> 15)) * 0x27d4eb2fu;
  h32 ^= h32 >> 15;
  h32 *= 0x85ebca77u;
  h32 ^= h32 >> 13;
  h32 *= 0xc2b2ae3du;
  h32 ^= h32 >> 16;
  return h32;
}

uint32_t getProbeSlot(uint64_t key)
{
  uint32_t hash = xxhash32(key);
  return uint32_t((uint64_t(hash) * Shader::HASH_TABLE_CAPACITY) >> 32);
}

uint32_t findProbe(int32_t3 probeGridIndex, uint32_t cascadeIndex)
{
  uint64_t key  = packProbeKey(probeGridIndex, cascadeIndex);
  uint32_t slot = getProbeSlot(key);

  for (uint32_t i = 0; i < MAX_SEARCH_STEPS; ++i)
  {
    Shader::ProbeHashEntry entry = renderer.radianceCascadesHashTable[slot];
    if (entry.key == key)
    {
      return entry.cascadeProbeIndex;
    }
    if (entry.key == EMPTY_KEY)
    {
      return INVALID_CASCADE_PROBE_INDEX;
    }
    slot = (slot + 1) & (Shader::HASH_TABLE_CAPACITY - 1);
  }

  return INVALID_CASCADE_PROBE_INDEX;
}

uint32_t getCascadeArrayOffset(uint32_t cascadeIndex)
{
  uint32_t cascadeArrayOffset = 0;
  for (uint32_t i = 0; i < cascadeIndex; ++i)
  {
    cascadeArrayOffset += renderer.radianceCascadesCounters[0].probeCounts[i];
  }
  return cascadeArrayOffset;
}

uint32_t getProbeRadianceCount(uint32_t cascadeIndex)
{
  return getHealpixDirectionCount(radianceCascadesPushConstant.cascade0SubdivisionCount + (cascadeIndex == 0 ? 0 : cascadeIndex - 1));
}

uint64_t getRadianceOffset(uint32_t cascadeIndex)
{
  uint64_t radianceOffset = 0;
  for (uint32_t i = 0; i < cascadeIndex; ++i)
  {
    radianceOffset += uint64_t(renderer.radianceCascadesCounters[0].probeCounts[i]) * getProbeRadianceCount(i);
  }
  return radianceOffset;
}

uint32_t2 decodeMorton(uint32_t code)
{
  uint32_t2 xy = uint32_t2(code, code >> 1) & 0x55555555;
  xy           = (xy | (xy >> 1)) & 0x33333333;
  xy           = (xy | (xy >> 2)) & 0x0F0F0F0F;
  xy           = (xy | (xy >> 4)) & 0x00FF00FF;
  xy           = (xy | (xy >> 8)) & 0x0000FFFF;
  return xy;
}

// From Gorski et al. 2005, "HEALPix: A Framework for High-Resolution Discretization and Fast Analysis of Data Distributed on the Sphere"
float3 getHealpixDirection(uint32_t p, uint32_t k)
{
  int32_t  nSide  = 1 << k;
  uint32_t f      = p >> (2 * k);
  uint32_t pPrime = p & ((1u << (2 * k)) - 1);
  int32_t2 xy     = int32_t2(decodeMorton(pPrime));

  int32_t fRow = int32_t(f / 4);
  int32_t F1   = fRow + 2;
  int32_t F2   = 2 * int32_t(f % 4) - fRow % 2 + 1;
  int32_t v    = xy.x + xy.y;
  int32_t h    = xy.x - xy.y;
  int32_t i    = F1 * nSide - v - 1;

  float   z;
  int32_t quadrantPixelCount;
  if (i < nSide)
  {
    z                  = 1.0 - float(i * i) / float(3 * nSide * nSide);
    quadrantPixelCount = i;
  }
  else if (i > 3 * nSide)
  {
    z                  = float((4 * nSide - i) * (4 * nSide - i)) / float(3 * nSide * nSide) - 1.0;
    quadrantPixelCount = 4 * nSide - i;
  }
  else
  {
    z                  = 4.0 / 3.0 - 2.0 * float(i) / float(3 * nSide);
    quadrantPixelCount = nSide;
  }

  float phi      = PI / 4.0 * (float(F2) + float(h) / float(quadrantPixelCount));
  float sinTheta = sqrt(1.0 - z * z);
  return float3(sinTheta * cos(phi), sinTheta * sin(phi), z);
}

uint32_t getHealpixDirectionCount(uint32_t k)
{
  return 12u << (2 * k);
}

float3 reconstructWorldPosition(float2 fragmentCoordinate, float depth)
{
  float2 screenPosition           = fragmentCoordinate / float2(renderer.camera.viewportWidth, renderer.camera.viewportHeight) * 2.0 - 1.0;
  float4 homogeneousWorldPosition = mul(renderer.camera.inverseViewProjectionMatrix, float4(screenPosition, depth, 1.0));
  return homogeneousWorldPosition.xyz / homogeneousWorldPosition.w;
}

float getProbeSpacing(uint32_t cascadeIndex)
{
  return radianceCascadesPushConstant.cascade0Spacing * float(1 << cascadeIndex);
}

float3 getProbePosition(int32_t3 probeGridIndex, uint32_t cascadeIndex)
{
  return (float3(probeGridIndex) + 0.5) * getProbeSpacing(cascadeIndex);
}

int32_t3 getTrilinearProbeGridIndex(float3 position, uint32_t cascadeIndex, uint32_t neighborIndex)
{
  return int32_t3(floor(position / getProbeSpacing(cascadeIndex) - 0.5)) + int32_t3((neighborIndex >> uint32_t3(2, 1, 0)) & 1);
}

float getTrilinearWeight(float3 position, uint32_t cascadeIndex, uint32_t neighborIndex)
{
  float3 probeGridPosition = position / getProbeSpacing(cascadeIndex) - 0.5;
  float3 fraction          = probeGridPosition - floor(probeGridPosition);
  float3 weights           = lerp(1.0 - fraction, fraction, float3((neighborIndex >> uint32_t3(2, 1, 0)) & 1));
  return weights.x * weights.y * weights.z;
}

void insertProbe(int32_t3 probeGridIndex, uint32_t cascadeIndex)
{
  uint64_t key  = packProbeKey(probeGridIndex, cascadeIndex);
  uint32_t slot = getProbeSlot(key);

  for (uint32_t i = 0; i < MAX_SEARCH_STEPS; ++i)
  {
    uint64_t oldKey;
    InterlockedCompareExchange(renderer.radianceCascadesHashTable[slot].key, EMPTY_KEY, key, oldKey);
    if (oldKey == EMPTY_KEY)
    {
      uint32_t cascadeProbeIndex;
      InterlockedAdd(renderer.radianceCascadesCounters[0].probeCounts[cascadeIndex], 1, cascadeProbeIndex);
      renderer.radianceCascadesProbeArray[getCascadeArrayOffset(cascadeIndex) + cascadeProbeIndex] = key;
      renderer.radianceCascadesHashTable[slot].cascadeProbeIndex                                   = cascadeProbeIndex;
      if (cascadeProbeIndex % 64 == 0)
      {
        InterlockedAdd(renderer.radianceCascadesDispatchCommands[0].linkUpperCascadeProbes[cascadeIndex].groupCountX, 1);
      }
      uint32_t probeRadianceCount         = getProbeRadianceCount(cascadeIndex);
      uint64_t firstThreadIndex           = uint64_t(cascadeProbeIndex) * probeRadianceCount;
      uint64_t endThreadIndex             = firstThreadIndex + probeRadianceCount;
      uint32_t radianceIntervalGroupCount = uint32_t((endThreadIndex + 63) / 64 - (firstThreadIndex + 63) / 64);
      if (radianceIntervalGroupCount > 0)
      {
        InterlockedAdd(renderer.radianceCascadesDispatchCommands[0].radianceInterval[cascadeIndex].groupCountX, radianceIntervalGroupCount);
      }
      return;
    }
    if (oldKey == key)
    {
      return;
    }
    slot = (slot + 1) & (Shader::HASH_TABLE_CAPACITY - 1);
  }

  InterlockedAdd(renderer.radianceCascadesCounters[0].hashTableOverflowCount, 1);
}

void insertTrilinearProbes(float3 position, uint32_t cascadeIndex)
{
  for (uint32_t i = 0; i < 8; ++i)
  {
    insertProbe(getTrilinearProbeGridIndex(position, cascadeIndex, i), cascadeIndex);
  }
}

float4 traceRadianceInterval(float3 origin, uint32_t directionIndex, uint32_t cascadeIndex)
{
  float  intervalLength = radianceCascadesPushConstant.cascade0IntervalScale * getProbeSpacing(cascadeIndex);
  float  intervalStart  = cascadeIndex == 0 ? 0.0 : intervalLength / 2.0;
  float3 direction      = getHealpixDirection(directionIndex, radianceCascadesPushConstant.cascade0SubdivisionCount + cascadeIndex);

  RayDesc ray;
  ray.Origin    = origin;
  ray.Direction = direction;
  ray.TMin      = 0.0;
  ray.TMax      = intervalLength;

  RayQuery<RAY_FLAG_NONE> rayQuery;
  rayQuery.TraceRayInline(renderer.tlas, RAY_FLAG_NONE, 0xFF, ray);
  rayQuery.Proceed();

  if (rayQuery.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
  {
    return float4(0.0, 0.0, 0.0, 1.0);
  }
  if (rayQuery.CommittedRayT() < intervalStart || !rayQuery.CommittedTriangleFrontFace())
  {
    return INVALID_RADIANCE_INTERVAL;
  }
  Shader::Primitive primitive = asset.primitives[rayQuery.CommittedGeometryIndex()];
  return float4(asset.materials[primitive.materialIndex].emissiveFactor, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void insertCascade0Probes(uint32_t3 pixel: SV_DispatchThreadID)
{
  if (any(pixel.xy >= uint32_t2(renderer.camera.viewportWidth, renderer.camera.viewportHeight)))
  {
    return;
  }

  float depth = renderer.depth[pixel.xy];
  if (depth == 1.0)
  {
    return;
  }

  float3   worldPosition      = reconstructWorldPosition(float2(pixel.xy) + 0.5, depth);
  int32_t3 baseProbeGridIndex = getTrilinearProbeGridIndex(worldPosition, 0, 0);

  // Neighboring pixels often share the same trilinear probes so dedup inserts within the wave
  bool isWaveLeader = false;
  while (true)
  {
    int32_t3 leaderBaseProbeGridIndex = WaveReadLaneFirst(baseProbeGridIndex);
    if (all(baseProbeGridIndex == leaderBaseProbeGridIndex))
    {
      isWaveLeader = WaveIsFirstLane();
      break;
    }
  }

  if (isWaveLeader)
  {
    insertTrilinearProbes(worldPosition, 0);
  }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void linkUpperCascadeProbes(uint32_t3 dispatchThread: SV_DispatchThreadID)
{
  uint32_t cascadeIndex    = radianceCascadesPushConstant.cascadeIndex;
  uint32_t lowerProbeCount = renderer.radianceCascadesCounters[0].probeCounts[cascadeIndex - 1];
  if (dispatchThread.x >= lowerProbeCount)
  {
    return;
  }

  uint32_t lowerProbeArrayIndex = getCascadeArrayOffset(cascadeIndex - 1) + dispatchThread.x;
  int32_t3 lowerProbeGridIndex  = unpackProbeGridIndex(renderer.radianceCascadesProbeArray[lowerProbeArrayIndex]);
  float3   lowerProbePosition   = getProbePosition(lowerProbeGridIndex, cascadeIndex - 1);

  insertTrilinearProbes(lowerProbePosition, cascadeIndex);

  // Trilinear visibility fix by tracing from lower probe to each upper probe and masking out occluded ones
  uint8_t upperProbeVisibilityMask = 0;
  for (uint32_t i = 0; i < 8; ++i)
  {
    float3 lowerToUpperProbe = getProbePosition(getTrilinearProbeGridIndex(lowerProbePosition, cascadeIndex, i), cascadeIndex) - lowerProbePosition;

    RayDesc ray;
    ray.Origin    = lowerProbePosition;
    ray.Direction = normalize(lowerToUpperProbe);
    ray.TMin      = 0.0;
    ray.TMax      = length(lowerToUpperProbe);

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rayQuery;
    rayQuery.TraceRayInline(renderer.tlas, RAY_FLAG_NONE, 0xFF, ray);
    rayQuery.Proceed();

    if (rayQuery.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
      upperProbeVisibilityMask |= uint8_t(1) << i;
    }
  }
  renderer.radianceCascadesUpperProbeVisibilityMasks[lowerProbeArrayIndex] = upperProbeVisibilityMask;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void traceProbeIntervals(uint32_t3 dispatchThread: SV_DispatchThreadID)
{
  uint32_t cascadeIndex       = radianceCascadesPushConstant.cascadeIndex;
  uint32_t probeRadianceCount = getProbeRadianceCount(cascadeIndex);
  uint32_t probeCount         = renderer.radianceCascadesCounters[0].probeCounts[cascadeIndex];
  if (dispatchThread.x >= probeCount * probeRadianceCount)
  {
    return;
  }

  uint64_t radianceIndex = getRadianceOffset(cascadeIndex) + uint64_t(dispatchThread.x);
  if (radianceIndex >= Shader::RADIANCE_CAPACITY)
  {
    return;
  }

  uint32_t cascadeProbeIndex = dispatchThread.x / probeRadianceCount;
  uint32_t probeArrayIndex   = getCascadeArrayOffset(cascadeIndex) + cascadeProbeIndex;
  int32_t3 probeGridIndex    = unpackProbeGridIndex(renderer.radianceCascadesProbeArray[probeArrayIndex]);
  float3   probePosition     = getProbePosition(probeGridIndex, cascadeIndex);

  uint32_t rayCount            = cascadeIndex == 0 ? 1 : 4;
  uint32_t firstDirectionIndex = dispatchThread.x % probeRadianceCount * rayCount;

  uint32_t upperCascadeIndex        = cascadeIndex + 1;
  bool     isTopCascade             = upperCascadeIndex == Shader::MAX_CASCADE_COUNT || renderer.radianceCascadesCounters[0].probeCounts[upperCascadeIndex] == 0;
  uint32_t upperProbeRadianceCount  = getProbeRadianceCount(upperCascadeIndex);
  uint64_t upperRadianceOffset      = getRadianceOffset(upperCascadeIndex);
  uint8_t  upperProbeVisibilityMask = isTopCascade ? uint8_t(0) : renderer.radianceCascadesUpperProbeVisibilityMasks[probeArrayIndex];

  uint32_t upperProbeRadianceOffsets[8];
  float    upperProbeWeights[8] = {};
  for (uint32_t i = 0; i < 8; ++i)
  {
    if ((upperProbeVisibilityMask >> i & 1) == 0)
    {
      continue;
    }

    uint32_t upperCascadeProbeIndex = findProbe(getTrilinearProbeGridIndex(probePosition, upperCascadeIndex, i), upperCascadeIndex);
    if (upperCascadeProbeIndex == INVALID_CASCADE_PROBE_INDEX)
    {
      continue;
    }

    uint64_t upperProbeRadianceOffset = upperRadianceOffset + uint64_t(upperCascadeProbeIndex) * upperProbeRadianceCount;
    if (upperProbeRadianceOffset + upperProbeRadianceCount > Shader::RADIANCE_CAPACITY)
    {
      continue;
    }

    upperProbeRadianceOffsets[i] = uint32_t(upperProbeRadianceOffset);
    upperProbeWeights[i]         = getTrilinearWeight(probePosition, upperCascadeIndex, i);
  }

  float3   radiance      = 0.0;
  uint32_t validRayCount = 0;
  for (uint32_t i = 0; i < rayCount; ++i)
  {
    float4 radianceInterval = traceRadianceInterval(probePosition, firstDirectionIndex + i, cascadeIndex);
    if (radianceInterval.a < 0.0)
    {
      continue;
    }

    if (radianceInterval.a > 0.0)
    {
      float3 upperRadiance       = 0.0;
      float  upperRadianceWeight = 0.0;
      for (uint32_t j = 0; j < 8; ++j)
      {
        if (upperProbeWeights[j] == 0.0)
        {
          continue;
        }

        float4 upperRadianceInterval = float4(renderer.radianceCascadesRadiance[upperProbeRadianceOffsets[j] + firstDirectionIndex + i]);
        float  weight                = upperProbeWeights[j] * upperRadianceInterval.a;
        upperRadiance += weight * upperRadianceInterval.rgb;
        upperRadianceWeight += weight;
      }

      if (upperRadianceWeight > 0.0)
      {
        radianceInterval.rgb += radianceInterval.a * upperRadiance / upperRadianceWeight;
      }
    }

    radiance += radianceInterval.rgb;
    ++validRayCount;
  }

  float3 averagedRadiance                                    = radiance / float(max(validRayCount, 1));
  float  validRayFraction                                    = float(validRayCount) / float(rayCount);
  renderer.radianceCascadesRadiance[uint32_t(radianceIndex)] = half4(float4(averagedRadiance, validRayFraction));
}

[shader("vertex")]
float4 deferredShadingVertexMain(uint32_t vertexIndex: SV_VulkanVertexID) : SV_Position
{
  float2 uv = float2((vertexIndex << 1) & 2, vertexIndex & 2);
  return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 deferredShadingFragmentMain(float4 fragmentPosition: SV_Position) : SV_Target
{
  uint32_t2 pixel = uint32_t2(fragmentPosition.xy);
  float     depth = renderer.depth[pixel];
  if (depth == 1.0)
  {
    discard;
  }

  float3   worldPosition  = reconstructWorldPosition(fragmentPosition.xy, depth);
  uint32_t directionCount = getHealpixDirectionCount(radianceCascadesPushConstant.cascade0SubdivisionCount);

  uint32_t probeRadianceOffsets[8];
  float    probeWeights[8]  = {};
  bool     isAnyProbeStored = false;
  for (uint32_t i = 0; i < 8; ++i)
  {
    uint32_t cascadeProbeIndex = findProbe(getTrilinearProbeGridIndex(worldPosition, 0, i), 0);
    if (cascadeProbeIndex == INVALID_CASCADE_PROBE_INDEX)
    {
      continue;
    }

    uint64_t probeRadianceOffset = uint64_t(cascadeProbeIndex) * directionCount;
    if (probeRadianceOffset + directionCount > Shader::RADIANCE_CAPACITY)
    {
      continue;
    }

    probeRadianceOffsets[i] = uint32_t(probeRadianceOffset);
    probeWeights[i]         = getTrilinearWeight(worldPosition, 0, i);
    isAnyProbeStored        = true;
  }
  if (!isAnyProbeStored)
  {
    return 0.0;
  }

  float3 normal     = renderer.normal[pixel].xyz;
  float3 irradiance = 0.0;
  for (uint32_t i = 0; i < directionCount; ++i)
  {
    float cosine = dot(normal, getHealpixDirection(i, radianceCascadesPushConstant.cascade0SubdivisionCount));
    if (cosine <= 0.0)
    {
      continue;
    }

    float3 radiance       = 0.0;
    float  radianceWeight = 0.0;
    for (uint32_t j = 0; j < 8; ++j)
    {
      if (probeWeights[j] == 0.0)
      {
        continue;
      }

      float4 radianceInterval = float4(renderer.radianceCascadesRadiance[probeRadianceOffsets[j] + i]);
      float  weight           = probeWeights[j] * radianceInterval.a;
      radiance += weight * radianceInterval.rgb;
      radianceWeight += weight;
    }

    if (radianceWeight > 0.0)
    {
      irradiance += radiance / radianceWeight * cosine;
    }
  }
  irradiance *= 4.0 * PI / float(directionCount);

  float3 albedo = renderer.albedo[pixel].rgb;
  return float4(albedo / PI * irradiance, 0.0);
}
