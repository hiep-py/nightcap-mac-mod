// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_SRC_METAL_AO_SCALE_H_
#define NIGHTCAP_SRC_METAL_AO_SCALE_H_

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace nightcap::air {
struct EntryPoint;
}

namespace nightcap::metal {

class Function;
struct StageBindings;

// AoBlurUpsampleCS writes one ambient occlusion pixel a thread and finds what
// it reads at its grid position times CB1's SSAOParams (bytes 32 to 47), each
// 1 / the size the client asked for. Defined with the render scale, in
// render_scale.cc.
struct AoSlots {
    std::uint32_t constants = 0;
    std::uint32_t output = 0;
};
inline constexpr std::size_t kSsaoParamsAt = 32;

std::optional<AoSlots> AoUpsampleSlots(const Function& kernel, const air::EntryPoint& entry);

// Before a dispatch whose output was asked at `asked` and made at `made`.
void ScaleAoSize(const StageBindings& kernel, std::uint32_t slot, VkExtent2D asked, VkExtent2D made);
// Roblox's ambient occlusion passes step between texels by CB1's
// TextureSize.zw (bytes 8 to 15), and their blurs by SSAOParams.xy, each
// 1 / the size asked. On an image made smaller that step is under one texel,
// so neighbours repeat and flat surfaces band; each becomes 1 / made.
inline constexpr std::size_t kTextureStepAt = 8;
struct AoSize {
    VkExtent2D asked{};
    VkExtent2D made{};
};
std::optional<std::uint32_t> AoStepsSlot(const Function& fragment, const air::EntryPoint& entry);
// Returns SkipFlag bitmask for skippable fragment shaders (AO, SunRays, Clouds, DoF).
std::uint8_t SkipFlagsForShader(const Function& fragment);
// Before such a draw. `sizes` are what a step may be 1 / asked of: the pass and its scaled inputs.
void ScaleAoSteps(const StageBindings& fragment, std::uint32_t slot, std::span<const AoSize> sizes);

// The threadgroups that cover `made` as `groups` covered `asked`.
std::array<std::uint32_t, 3> ScaledGroups(const std::array<std::uint32_t, 3>& groups,
                                          const std::array<std::uint32_t, 3>& threads_per_group, VkExtent2D asked,
                                          VkExtent2D made);

}

#endif
