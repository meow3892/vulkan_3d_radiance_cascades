# Vulkan 3D Radiance Cascades

This project implements sparse radiance cascades in Vulkan with ray queries, computing single bounce diffuse global illumination without specular, with emissive meshes as the only light sources

Written in plain Vulkan without any abstraction layer

I use HEALPix for ray directions and implement trilinear fix, which traces from each lower probe to its upper probes and skips the occluded ones when merging

Probes use a 4M entry hash table and a 512 MB radiance buffer

Cascade 0 is interpolated to pixels without visibility checks, which causes light leaking, and its radiance is integrated directly in the fragment shader instead of being pre-integrated per probe

I built this by watching Alexander Sannikov's sparse radiance cascades videos, his version also has cascade 0 LOD which I did not implement, so on far geometry the world positions of neighboring pixels get too far apart to share trilinear probes and it becomes extremely expensive, you can check out his implementation on [his channel](https://www.youtube.com/@Alexander_Sannikov)

This is plain sparse radiance cascades, which has aliasing artifacts due to over-occlusion from probes recessed into surfaces, a new method called Split Radiance Cascades solves this with ray splitting, check out [the paper](https://arxiv.org/pdf/2607.20384)

![Japanese town street](docs/japanese_town_street.png)

Stylized Little Japanese Town Street by Michal Solarek is published on Sketchfab under CC BY 4.0, I removed its textures and materials and made some parts emissive to test global illumination, check out [the original model](https://sketchfab.com/3d-models/stylized-little-japanese-town-street-200fc33b8a2b4da98e71590feeb255a8)

![Cornell box](docs/cornell_box.png)

Aliasing shows as stripes on the tall block and around where the blocks meet the floor

## Requirements

- GPU supporting Vulkan 1.3 with `VK_KHR_acceleration_structure` and `VK_KHR_ray_query`
- Vulkan SDK
- CMake

## Controls

- `RMB` + `WASD` to move camera
- `Space` / `LCtrl` to move up / down
- `1` / `2` / `3` / `4` for lit / albedo / normal / depth view
- `F1` to toggle GUI

## References

- Sannikov 2023, "Radiance Cascades: A Novel Approach to Calculating Global Illumination"
- Osborne and Sannikov 2024, "Radiance Cascades: A Novel High-Resolution Formal Solution for Multidimensional Non-LTE Radiative Transfer"
- Gorski et al. 2005, "HEALPix: A Framework for High-Resolution Discretization and Fast Analysis of Data Distributed on the Sphere"
