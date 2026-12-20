<div align="center">
  <img src="assets/logo.svg" alt="Nightcap logo" width="128">
  <h1>Nightcap Mac — Performance &amp; FrameGen Mod</h1>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg" alt="License: GPL-3.0-or-later"></a>
    <img src="https://img.shields.io/badge/Vulkan-1.3-AC162C?logo=vulkan&logoColor=white" alt="Vulkan 1.3">
    <a href="https://github.com/CoderDayton/nightcap-mac"><img src="https://img.shields.io/badge/based%20on-CoderDayton%2Fnightcap--mac-24292f?logo=github" alt="Based on CoderDayton/nightcap-mac"></a>
  </p>
  <p>
    <a href="#benchmarks">Benchmarks</a> ·
    <a href="#whats-new-in-this-mod">Features</a> ·
    <a href="#build--install">Build</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#environment-variable-reference">Env Vars</a> ·
    <a href="#upstream-docs">Docs</a>
  </p>
</div>

> **Attribution:** This repository is a modified performance fork of
> **[CoderDayton/nightcap-mac](https://github.com/CoderDayton/nightcap-mac)**
> (licensed under [GPL-3.0-or-later](LICENSE)), a Mach-O loader and Darwin
> compatibility layer that runs Roblox's x86-64 macOS desktop client directly on
> Linux using Vulkan. All credit for the core loader, Metal-to-Vulkan translator,
> launcher, and upstream upscaling integration goes to the original Nightcap
> authors.

This fork (`nightcap-mac-mod`) targets **integrated GPUs (iGPUs) and low-end
Vulkan hardware** on Linux—originally tuned and measured on an Intel HD Graphics
530 (Skylake GT2, 24 EU)—adding:

- **`Nightcap-FG`:** A custom Vulkan frame-generation engine with a dedicated
  4-semaphore swapchain acquire pool, 1/8-res optical flow, 1/4-res reverse-Z
  3D depth disocclusion, and 4 modes (`dlss` 2×, `spacewarp`, `3x`, `4x`).
- **Fast 1-Pass Spatial Upscaler + Edge-Directed FXAA Lite:** Replaces the
  heavy multi-pass SGSR 2 pipeline with a fast bilinear + edge-attenuated CAS +
  4-tap diagonal FXAA Lite pass.
- **Zero-Extra-Pass Shader Pack:** Built-in presets (`hd530`, `cinema`, `anime`,
  `crisp`, `night`) executed directly inside `sa-rcas.frag`.
- **iGPU & Vulkan Pipeline Optimizations:** Automatic negative mip LOD bias +
  anisotropic filtering, GPU-timing DRS, half-rate shadow caching & scaling,
  safe shader skipping, UMA zero-copy uploads, persistent `VkPipelineCache` /
  SPIR-V disk caching, SGSR 2 Lite, and Vulkan-safe fast-math.

Every mod is controlled via `NIGHTCAP_MOD_*` environment variables and can be
toggled independently without patching or modifying the Roblox client.

---

## Benchmarks

Measured side-by-side at **1920×1080** on real hardware running *Anime
Adventures* (Roblox):

- **Machine:** Dell Latitude E5470 · Intel Core i7-6820HQ (4C/8T) · Intel HD
  Graphics 530 (Skylake-H GT2, 24 EU) · 16 GiB RAM
- **OS:** Fedora 45 (KDE Plasma Wayland, 60 Hz panel)
- **Baseline:** Stock `nightcap-mac` AppImage (SGSR 2, 3 swapchain images, FG off)
- **Modded:** `nightcap-mac-mod` via `./tools/nightcap-mod.sh` (Fast 1-Pass +
  FXAA Lite + `hd530` preset + DRS 40–80% + Shadow 50% @ 1/2 rate + AO off +
  `clouds` skip + Nightcap-FG `dlss` 2×, 6 swapchain images)

| Scenario | Stock Nightcap (SGSR 2, No FG) | Nightcap-Mod (Fast 1-Pass + FG 2×) | Speedup |
| :--- | :--- | :--- | :--- |
| **Graphics Low (1/10)** *(MangoHud)* | `17–23 FPS` (`~44–59 ms`) | **`35–64 FPS`** (`~16–28 ms`) | **~2.4× FPS** |
| **Graphics Max (10/10)** *(MangoHud)* | `8–12 FPS` (`~82–127 ms`) | **`22–26 FPS`** (`~39–46 ms`) | **~2.5× FPS** |
| **1:1 Split-Screen (Low 1/10)** *(MangoHud)* | `26–29 FPS` (`~35–39 ms`) | **`36–50 FPS`** (`~20–28 ms`) | **~1.6× FPS** |
| **Upscale Pass GPU Cost** | `~17 ms` (Stock SGSR 2) | **`~3–6 ms`** (Fast 1-Pass + FXAA) | **~3–5× cheaper** |

Verified Nightcap-FG session telemetry (`skip acq=0` across every 10-second window):

```text
[nightcap-mod] FrameGen(dlss): 10.0s real 27.7 fps -> out 55.4 fps (+278 gen, skip acq=0 cut=0), fg_gpu 6.77 ms
[nightcap-mod] FrameGen(dlss): 10.0s real 21.5 fps -> out 42.5 fps (+211 gen, skip acq=0 cut=4), fg_gpu 6.03 ms
[nightcap-mod] FrameGen(dlss): 10.1s real 18.8 fps -> out 37.6 fps (+189 gen, skip acq=0 cut=0), fg_gpu 7.58 ms
[nightcap-mod] FrameGen(dlss): 10.1s real 12.5 fps -> out 25.0 fps (+126 gen, skip acq=0 cut=0), fg_gpu 6.29 ms
[nightcap-mod] FrameGen(dlss): 10.1s real 12.2 fps -> out 24.3 fps (+123 gen, skip acq=0 cut=0), fg_gpu 6.16 ms
```

*Note: Frame generation doubles visual smoothness and presented frame rate; it
does not reduce native game simulation latency. For the lowest input latency in
fast camera turns, try `NIGHTCAP_MOD_FG_MODE=spacewarp`.*

---

## What's New in This Mod

### 1. `Nightcap-FG` — Custom Vulkan Frame Generation
Located in `src/upscale/framegen.cc`, `include/nightcap/upscale/framegen.h`, and
`src/upscale/shaders/fg_*.{comp,frag}`:

- **Dedicated 4-Semaphore Acquire Pool:** `VulkanSwapchain` allocates 6 images
  plus a 4-semaphore `extra_spares_` pool so `TryAcquireSameGeneration()` never
  contends with the client's primary `spare_acquire_` semaphore (`skip acq=0`).
- **Low-Bandwidth Motion & Depth Pipeline:**
  - `fg_luma.comp` — downsamples frames for optical flow.
  - `fg_depth_down.comp` — resolves Roblox reverse-Z 3D depth (standard &
    multisampled) to 1/4 display resolution (`R32_SFLOAT`).
  - `fg_flow.comp` — 1/8-res motion estimation with a fast 5-tap cross + 4-dir
    diamond search seeded by 3D depth.
  - `fg_smooth.comp` — depth-aware bilateral flow smoothing to prevent
    foreground silhouettes from smearing onto the background.
  - `fg_warp.frag` — confidence-gated disocclusion warping with hard depth cuts
    and aggressive fallback snapping to reduce ghosting.
- **4 Modes (`NIGHTCAP_MOD_FG_MODE`):**
  - `dlss` *(default, recommended)*: Clean 2× interpolated output with capped
    pacing wait.
  - `spacewarp`: Low-latency mouse-extrapolated warping driven by a lock-free
    SDL3 relative mouse accumulator (`include/nightcap/base/fg_mouse.h`).
  - `3x`: Adaptive 1×/2×/3× multi-frame generation.
  - `4x`: Auto-60 adaptive 1×/2×/3×/4× multi-frame generation.
- **Opt-In Quality Flags:** `NIGHTCAP_MOD_FG_SPLIT=1` (pure-3D split-layer
  capture so UI stays unwarped; heavier on DDR4 bandwidth) and
  `NIGHTCAP_MOD_FG_SHARP=1` (5-tap Catmull-Rom sharp warp).

### 2. Fast 1-Pass Upscaler + Edge-Directed FXAA Lite
Implemented in `src/upscale/shaders/sa-rcas.frag` and `src/upscale/sharpen.cc`:

- Bypasses SGSR 2's heavy temporal compute passes when
  `NIGHTCAP_MOD_FAST_UPSCALE=1`.
- Combines bilinear scaling with edge-attenuated Contrast Adaptive Sharpening
  (CAS) and a 4-tap diagonal **FXAA Lite** shimmer filter (`NIGHTCAP_MOD_FXAA=1`).

### 3. Zero-Extra-Pass Shader Pack
Executed inside the existing `sa-rcas.frag` pass with no additional render
target switches:

| Preset (`NIGHTCAP_MOD_PRESET`) | Character | Defaults (`vib / con / bloom / haze / vig / warm / lift / ao / clarity / aces`) |
| :--- | :--- | :--- |
| `hd530` *(recommended)* | Clean, balanced, zero extra depth taps | `0.20 / 0.08 / 0.00 / 0.00 / 0.07 / 0.03 / 0.00 / 0.00 / 0.22 / 0.35` |
| `cinema` | Warm filmic look with soft bloom & AO | `0.18 / 0.12 / 0.16 / 0.08 / 0.10 / 0.04 / 0.00 / 0.30 / 0.18 / 0.30` |
| `anime` | Vibrant, punchy highlights for stylized games | `0.30 / 0.08 / 0.22 / 0.07 / 0.00 / 0.03 / 0.02 / 0.30 / 0.18 / 0.30` |
| `crisp` | Minimal sharpening + subtle clarity | `0.12 / 0.06 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.20 / 0.00` |
| `night` | Cool tint, lifted shadows, bloom | `0.16 / 0.10 / 0.26 / 0.06 / 0.08 / -0.04 / 0.04 / 0.30 / 0.18 / 0.30` |

Every parameter can be overridden individually via environment variables.

### 4. iGPU & Vulkan Pipeline Optimizations
- **Auto Negative Mip LOD Bias + Anisotropic Filtering** (`src/metal/resources.cc`):
  Sets `mipLodBias = -log2(display / render)` and raises `maxAnisotropy` (2×–16×)
  so low-res textures stay crisp when upscaled.
- **GPU-Timing DRS** (`src/metal/render_scale.cc`, `src/metal/gpu_timing.cc`):
  Adjusts render scale smoothly between `DRS_MIN` and `DRS_MAX` using an EMA of
  real Vulkan timestamp frame times.
- **Shadow Map Scaling & Half-Rate Caching** (`src/metal/command.cc`,
  `src/metal/encode.cc`, `src/metal/scene_upscale.cc`): Scales shadow maps
  down to `25–100%` and optionally caches/skips shadow passes on alternating
  frames (`NIGHTCAP_MOD_SHADOW_RATE=2`).
- **Safe Shader Skipping** (`src/metal/pipeline.cc`, `src/metal/hd530_mods.cc`):
  Skips `ao` (HBAO/SSAO) and `clouds` cleanly. (`sunrays` is opt-in only and
  off by default because skipping it without clearing its half-float target can
  produce blocky artifacts in some games.)
- **UMA Zero-Copy Uploads** (`src/metal/upload_staging.cc`): Writes uploads
  `>= 64 KiB` directly into `DEVICE_LOCAL | HOST_VISIBLE` memory on iGPUs.
- **Persistent Caches:** Saves `VkPipelineCache` and translated SPIR-V shaders
  to disk (`~/.cache/nightcap/spirv-cache`) to cut repeat-launch stutter.
- **SGSR 2 Lite & Vulkan Fast-Math:** Skips opaque reactive-mask copies when
  using SGSR 2 (`NIGHTCAP_MOD_SGSR2_FAST=1`) and enables safe fast-math
  relaxations in AIR translation/shaders (`NIGHTCAP_MOD_FASTMATH=1`).

---

## Build & Install

You need Linux x86-64 and a GPU supporting **Vulkan 1.3**.

### Option A — Native Linux Build

Install the build dependencies listed in [CONTRIBUTING.md](CONTRIBUTING.md)
(plus `glslc` if you modify shaders), then build:

```sh
git clone --recursive https://github.com/hiep-py/nightcap-mac-mod.git
cd nightcap-mac-mod

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

To install locally without touching system directories:

```sh
cmake --install build --prefix "$HOME/.local/opt/nightcap-mac-mod"
```

### Option B — Containerized Fedora 45 Build (Podman)

A ready-to-use builder definition is included in [`Containerfile.mod`](Containerfile.mod):

```sh
podman build -f Containerfile.mod -t nightcap-mac-mod-build:fedora-45 .

mkdir -p "$HOME/.cache/nightcap-mod-cache/build"
podman run --rm \
  -v "$PWD:/src:Z" \
  -v "$HOME/.cache/nightcap-mod-cache:/cache:Z" \
  nightcap-mac-mod-build:fedora-45 \
  bash -c 'cmake -S /src -B /cache/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build /cache/build -j"$(nproc)"'
```

### Rebuilding Shaders

If you edit any shader in `src/upscale/shaders/`:

```sh
./tools/upscale/compile-shaders.sh
```

Requires `glslc` (`shaderc`) to regenerate `src/upscale/shaders.inc`.

---

## Quick Start

Use the portable launcher [`tools/nightcap-mod.sh`](tools/nightcap-mod.sh)
with the recommended iGPU preset enabled by default:

```sh
./tools/nightcap-mod.sh
```

It automatically resolves `$NIGHTCAP_BIN`, then
`~/.local/opt/nightcap-mac-mod/bin/nightcap`, then `nightcap` in `$PATH`.

Common overrides:

```sh
# Use a custom binary path
NIGHTCAP_BIN=./build/nightcap ./tools/nightcap-mod.sh

# Switch FrameGen mode (dlss | spacewarp | 3x | 4x)
NIGHTCAP_MOD_FG_MODE=spacewarp ./tools/nightcap-mod.sh

# Disable FrameGen to compare raw FPS
NIGHTCAP_MOD_FRAMEGEN=0 ./tools/nightcap-mod.sh

# Try the Anime shader preset
NIGHTCAP_MOD_PRESET=anime ./tools/nightcap-mod.sh

# Print GPU & upscaler timing every 10 seconds
NIGHTCAP_GPU_REPORT=10 ./tools/nightcap-mod.sh
```

---

## Environment Variable Reference

### Core Performance & Frame Generation

| Variable | Values | Launcher Default | Code Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `NIGHTCAP_MOD_ANISO` | `0`, `2`–`16` | `4` | `0` (client) | Minimum anisotropic filtering on linear mipmapped samplers |
| `NIGHTCAP_MOD_MIP_BIAS` | `auto`, `off`, `<float>` | `auto` | `auto` | Automatic `-log2(display / render)` mip LOD bias, off, or fixed offset |
| `NIGHTCAP_MOD_DRS` | `0` / `1` | `1` | `0` | Enable GPU-timing Dynamic Resolution Scaling |
| `NIGHTCAP_MOD_DRS_MIN` | `35`–`95` | `40` | `50` | Minimum DRS render scale (%) |
| `NIGHTCAP_MOD_DRS_MAX` | `DRS_MIN`–`100` | `80` | `85` | Maximum DRS render scale (%) |
| `NIGHTCAP_MOD_AO` | `on` / `off` | `off` | `on` | Skip HBAO/SSAO fragment passes |
| `NIGHTCAP_MOD_SKIP` | CSV: `ao,clouds,dof,sunrays` | `clouds` | *(empty)* | Selectively skip expensive passes (`sunrays` opt-in only) |
| `NIGHTCAP_MOD_SHADOW_SCALE` | `25`–`100` | `50` | `100` | Scale shadow map resolution (%) |
| `NIGHTCAP_MOD_SHADOW_RATE` | `1`–`4` | `2` | `1` | Shadow update divider (`2` = half-rate shadow caching) |
| `NIGHTCAP_MOD_UMA` | `auto` / `1` / `0` | `auto` | `0` | Zero-copy upload bypass (`>= 64 KiB`) for iGPUs |
| `NIGHTCAP_MOD_PIPELINE_CACHE` | `0` / `1` | `1` | `0` | Persist `VkPipelineCache` across runs |
| `NIGHTCAP_MOD_SPIRV_CACHE` | `0` / `1` | `1` | `0` | Cache translated SPIR-V shaders on disk |
| `NIGHTCAP_MOD_SGSR2_FAST` | `0` / `1` | `1` | `0` | SGSR 2 Lite: skip opaque reactive-mask copy |
| `NIGHTCAP_MOD_FASTMATH` | `0` / `1` | `1` | `0` | Enable Vulkan-safe fast-math shader translation flags |
| `NIGHTCAP_MOD_FAST_UPSCALE` | `0` / `1` | `1` | `0` | Use Fast 1-Pass spatial upscaler instead of SGSR 2 |
| `NIGHTCAP_MOD_FRAMEGEN` | `0` / `1` | `1` | `0` | Enable custom `Nightcap-FG` Vulkan frame generation |
| `NIGHTCAP_MOD_FG_MODE` | `dlss`, `spacewarp`, `3x`, `4x` | `dlss` | `dlss` | Frame generation strategy (2× recommended) |
| `NIGHTCAP_MOD_FG_SPLIT` | `0` / `1` | `0` | `0` | Opt-in pure-3D split-layer capture (no UI warp; heavier) |
| `NIGHTCAP_MOD_FG_SHARP` | `0` / `1` | `0` | `0` | Opt-in 5-tap Catmull-Rom sharp warp (heavier) |

### Anti-Aliasing & Zero-Extra-Pass Shader Pack

| Variable | Values | Launcher Default | Description |
| :--- | :--- | :--- | :--- |
| `NIGHTCAP_MOD_FXAA` | `0`, `1`, or `0.0`–`1.0` | `1` | Edge-Directed FXAA Lite strength in Fast 1-Pass |
| `NIGHTCAP_MOD_RESHADE` | `0` / `1` | `1` | Master toggle for the `sa-rcas.frag` shader pack |
| `NIGHTCAP_MOD_PRESET` | `hd530`, `cinema`, `anime`, `crisp`, `night`, `custom` | `hd530` | Color/tone preset |
| `NIGHTCAP_MOD_VIBRANCE` | `-0.5` to `1.0` | *(preset)* | Adaptive vibrance boost |
| `NIGHTCAP_MOD_CONTRAST` | `0.0` to `0.5` | *(preset)* | Subtle filmic S-curve contrast |
| `NIGHTCAP_MOD_DEBAND` | `0.0` to `1.0` | *(preset)* | 1/255 dithering to remove sky/fog banding |
| `NIGHTCAP_MOD_FAKE_BLOOM` | `0.0` to `1.0` | *(preset)* | Single-pass fake highlight bloom |
| `NIGHTCAP_MOD_HAZE` | `0.0` to `0.5` | *(preset)* | Atmospheric haze blend |
| `NIGHTCAP_MOD_VIGNETTE` | `0.0` to `0.5` | *(preset)* | Edge vignette intensity |
| `NIGHTCAP_MOD_WARMTH` | `-0.25` to `0.25` | *(preset)* | Warm/cool color temperature shift |
| `NIGHTCAP_MOD_SHADOW_LIFT` | `0.0` to `0.25` | *(preset)* | Lift crushed dark shadows |
| `NIGHTCAP_MOD_CONTACT_AO` | `0.0` to `1.0` | *(preset)* | Opt-in 4-tap depth contact AO (`0.00` in `hd530`) |
| `NIGHTCAP_MOD_CLARITY` | `0.0` to `1.0` | *(preset)* | Local clarity micro-contrast |
| `NIGHTCAP_MOD_ACES` | `0.0` to `1.0` | *(preset)* | ACES Filmic highlight roll-off blend |

---

## Upstream Docs

- [Configuration](docs/CONFIGURATION.md): settings, YAML keys, and commands
- [FFlags](docs/FFLAGS.md): Roblox's hidden engine flags
- [Performance](docs/PERFORMANCE.md): upstream upscaler analysis and profiling
- [VR](docs/VR.md): OpenXR headset notes
- [Privacy](docs/PRIVACY.md): what Nightcap stores and connects to
- [Contributing](CONTRIBUTING.md): dependencies, code map, and conventions

## License & Disclaimer

Licensed under **[GPL-3.0-or-later](LICENSE)**.

This is an independent community modification based on
[CoderDayton/nightcap-mac](https://github.com/CoderDayton/nightcap-mac). It is
not affiliated with Roblox Corporation and does not distribute the Roblox
client.
