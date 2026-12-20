// Copyright 2026 nightcap-mac-mod
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_SRC_METAL_HD530_MODS_H_
#define NIGHTCAP_SRC_METAL_HD530_MODS_H_

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>

namespace nightcap::metal {

enum class MipBiasMode : std::uint8_t {
    kAuto,
    kOff,
    kFixed,
};

enum SkipFlag : std::uint8_t {
    kSkipNone = 0,
    kSkipAo = 1U << 0,
    kSkipSunRays = 1U << 1,
    kSkipClouds = 1U << 2,
    kSkipDof = 1U << 3,
};

struct Hd530Mods {
    // Mod 1: Anisotropic filtering & mip LOD bias override.
    int aniso = 0;  // 0/1 = leave client setting; 2/4/8/16 = minimum AF on linear mipmapped samplers.
    MipBiasMode mip_bias_mode = MipBiasMode::kAuto;
    float mip_bias_fixed = 0.0F;

    // Mod 3: GPU-timing dynamic resolution scale controller.
    bool drs_enabled = false;
    int drs_min = 50;
    int drs_max = 85;

    // Mod 4: Selective shader skip & shadow map scale.
    bool ao_off = false;
    bool skip_sunrays = false;
    bool skip_clouds = false;
    bool skip_dof = false;
    int shadow_scale = 100;  // 25..100
    int shadow_rate = 1;     // 1 = every frame, 2 = half-rate shadow caching, up to 4.

    // Mod 5: UMA zero-copy upload bypass for integrated GPUs (>= 64 KiB).
    bool uma_zero_copy = false;

    // Wave #2: Persistent caches & SGSR 2 Lite.
    bool pipeline_cache = false;
    bool spirv_cache = false;
    bool sgsr2_fast = false;
    bool fast_upscale = false;

    // Wave #4: Experimental Nightcap-FG 2x frame generation.
    bool framegen = false;
    // Wave #5/#6: Breakthrough Nightcap-FG v2/v3 modes.
    enum class FgMode : std::uint8_t { kDlss, kSpaceWarp, kMulti3x, kAuto4x };
    FgMode fg_mode = FgMode::kDlss;
    bool fg_split = false;
    bool fg_sharp = false;
};

struct FrameGenCamera {
    std::array<float, 16> clip_to_previous{};
    bool reset = true;
    bool valid = false;
    VkImageView pure3d_view = VK_NULL_HANDLE;
    VkExtent2D pure3d_extent{};
    VkImageView depth_view = VK_NULL_HANDLE;
    VkExtent2D depth_extent{};
    std::shared_ptr<const void> pure3d_keep;
    std::shared_ptr<const void> depth_keep;
};

void PublishFrameGenScene(FrameGenCamera packet);
void PublishFrameGenCamera(const std::array<float, 16>& clip_to_previous, bool reset);
FrameGenCamera TakeFrameGenCamera();

std::uint64_t ShadowFrameCounter();
void AdvanceShadowFrame();

const Hd530Mods& GetHd530Mods();

}  // namespace nightcap::metal

#endif
