// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "render_scale.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <sys/mman.h>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <string_view>
#include <string>
#include <vector>

#include "bindings.h"
#include "ao_scale.h"
#include "bloom_scale.h"
#include "hd530_mods.h"
#include "nightcap/air/metallib.h"
#include "nightcap/metal/pipeline.h"
#include "nightcap/metal/shader.h"
#include "nightcap/metal/upscale.h"

namespace nightcap::metal {
namespace {

constexpr std::uint32_t kHalvings = 5;

std::atomic<int> g_percent{100};
// Width in the high half, height in the low.
std::atomic<std::uint64_t> g_screen{0};
std::atomic<bool> g_told_readable{false};
std::atomic<int> g_told_written{0};

constexpr std::string_view kAoShaders[] = {"AoBlurUpsampleCS"};
constexpr std::string_view kAoParamsType = "CB1";
std::vector<std::uint64_t> g_ao_fingerprints;
// Every pass of Roblox's ambient occlusion, HBAO and SSAO, that reads TextureSize or SSAOParams.
constexpr std::string_view kAoStepShaders[] = {
    "HBAODepthDownFS",
    "GenNormalsFS",
    "GenNormalsTransitionAwareFS",
    "HbaoFS",
    "HbaoNormalBiasFS",
    "HbaoCompositFS",
    "HbaoCompositClippedFS",
    "SSAODepthDownFS",
    "SSAOFS",
    "SSAOBlurXFS",
    "SSAOBlurYFS",
    "DilateTemporalFS"};
std::vector<std::uint64_t> g_ao_step_fingerprints;
// Pure AO fragment shaders (excludes GenNormals* so non-AO lighting/SSR stays untouched).
constexpr std::string_view kAoSkipShaders[] = {
    "HBAODepthDownFS",
    "HbaoFS",
    "HbaoNormalBiasFS",
    "HbaoCompositFS",
    "HbaoCompositClippedFS",
    "SSAODepthDownFS",
    "SSAOFS",
    "SSAOBlurXFS",
    "SSAOBlurYFS",
    "DilateTemporalFS"};
std::vector<std::uint64_t> g_ao_skip_fingerprints;
constexpr std::string_view kSunRaysSkipShaders[] = {
    "SunRays6FS",
    "SunRays9FS",
    "SunRays12FS"};
std::vector<std::uint64_t> g_sunrays_skip_fingerprints;
constexpr std::string_view kCloudsSkipShaders[] = {
    "CloudsDist2dFS",
    "CloudsDistFS",
    "CloudsClearToSkyColorFS",
    "CloudsReprojectFilterFS",
    "CloudsCompLateCullFS",
    "CloudsCompSingleTapFS",
    "CloudsCompFS",
    "CloudsWind2dFS",
    "CloudsCompLateCullSingleTapFS",
    "CloudsBsmFS",
    "CloudsWindFS"};
std::vector<std::uint64_t> g_clouds_skip_fingerprints;
constexpr std::string_view kDofSkipShaders[] = {
    "DOFDownSampleColor2xFS",
    "DOFDownSampleCoCAvg4xFS",
    "DOFDownSampleCoCMin4xFS",
    "DOFDownSampleAndMaskFarFieldColorHorizontal2xFS",
    "DOFDownSampleCoCExtractAlphaMax4xFS",
    "DOFDownSampleAndComputeFarCoCHorizontal4xFS",
    "DOFDownSampleAndMaskNearFieldColorHorizontal2xFS",
    "DOFDownSampleAndMaskNearFieldColorHorizontal4xFS",
    "DOFEdgeFattenFS",
    "DOFFullscreenFarFieldCoCFS",
    "DOFDownSampleCoCMax4xFS",
    "DOFResolveNearFS",
    "DOFResolveFarFS",
    "DOFFullscreenNearFieldCoCFS"};
std::vector<std::uint64_t> g_dof_skip_fingerprints;
std::mutex g_ao_lock;
// What ScaleAoSteps wrote, by address, under g_ao_lock.
std::unordered_map<const std::byte*, float> g_ao_written;
constexpr std::size_t kMostAoWritten = 1024;
// Once per constant: a value that is neither k / asked nor k / made means k was read wrong.
void TellUnfitted(const Fit (&fits)[2], const std::byte* at, const char* what, float k, VkExtent2D asked) {
    if (fits[0] != Fit::kUnknown && fits[1] != Fit::kUnknown) return;
    static std::mutex lock;
    static std::vector<std::string> told;
    const std::lock_guard guard(lock);
    if (std::ranges::find(told, what) != told.end()) return;
    told.emplace_back(what);
    float now[2];
    std::memcpy(now, at, sizeof now);
    std::fprintf(stderr, "[upscale] %s is (%g, %g), not %g / %ux%u: left as is\n", what, now[0], now[1], k, asked.width,
                 asked.height);
}

bool Divides(std::uint32_t part, std::uint32_t whole, std::uint32_t halvings) {
    const std::uint32_t step = 1U << halvings;
    return part == whole >> halvings || part == (whole + step - 1) >> halvings;
}

// One or two channels: never a scene's colour, which holds red, green, blue and alpha.
bool FewChannels(std::uint64_t mtl_pixel_format) {
    const std::optional<PixelFormat> format = FindPixelFormat(mtl_pixel_format);
    if (!format || format->aspects != VK_IMAGE_ASPECT_COLOR_BIT) return false;
    const auto in = [f = format->format](VkFormat first, VkFormat last) { return f >= first && f <= last; };
    return in(VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_SRGB) || in(VK_FORMAT_R16_UNORM, VK_FORMAT_R16G16_SFLOAT) ||
           in(VK_FORMAT_R32_UINT, VK_FORMAT_R32G32_SFLOAT);
}

std::uint32_t Scale(std::uint32_t value, int percent) {
    return std::max<std::uint32_t>(
        1, static_cast<std::uint32_t>((static_cast<std::uint64_t>(value) * static_cast<std::uint64_t>(percent) + 50) /
                                      100));
}

// The screen's side made at `percent`, to the nearest multiple of 4, so its half and quarter (AO's) are exact.
std::uint32_t ScaleScreen(std::uint32_t side, int percent) {
    constexpr std::uint32_t kStep = 4;
    const std::uint32_t scaled = Scale(side, percent);
    const std::uint32_t aligned = (scaled + kStep / 2) / kStep * kStep;
    return aligned == 0 || aligned > side ? scaled : aligned;
}

// One `halvings` step below the screen's made side, rounded to nearest.
std::uint32_t Halve(std::uint32_t made_screen, std::uint32_t halvings) {
    const std::uint32_t step = 1U << halvings;
    return std::max<std::uint32_t>(1, (made_screen + step / 2) >> halvings);
}

}

ScaledTarget FitTarget(const TextureDescriptor& d, VkExtent2D screen, int percent) {
    // Mod 4: Shadow map scaling for square private depth-only render targets.
    if (const int shadow_scale = GetHd530Mods().shadow_scale; shadow_scale < 100) {
        const bool shadow_type = (d.type == TextureType::k2D && d.array_length == 1) ||
                                 (d.type == TextureType::k2DArray && d.array_length <= 8);
        if (shadow_type && (d.usage & kTextureUsageRenderTarget) != 0 && d.mip_levels == 1 &&
            d.storage == StorageMode::kPrivate && d.width == d.height && d.width >= 1024) {
            if (const std::optional<PixelFormat> fmt = FindPixelFormat(d.pixel_format);
                fmt && (fmt->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                (fmt->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
                const std::uint32_t raw = Scale(d.width, shadow_scale);
                const std::uint32_t aligned = std::clamp<std::uint32_t>((raw + 32) / 64 * 64, 256, d.width);
                if (aligned < d.width) {
                    static std::mutex shadow_log_lock;
                    static std::vector<std::uint32_t> logged_sizes;
                    {
                        const std::lock_guard guard(shadow_log_lock);
                        const std::uint32_t key = (d.width << 8) | d.array_length;
                        if (std::ranges::find(logged_sizes, key) == logged_sizes.end()) {
                            logged_sizes.push_back(key);
                            std::fprintf(stderr, "[nightcap-mod] shadow map %ux%u (layers=%u) scaled to %ux%u\n",
                                         d.width, d.height, d.array_length, aligned, aligned);
                        }
                    }
                    return {TargetFit::kScaled, {aligned, aligned}};
                }
            }
        }
    }
    if (percent <= 0 || percent >= 100 || screen.width == 0 || screen.height == 0) return {};
    if (d.type != TextureType::k2D && d.type != TextureType::k2DMultisample) return {};
    if ((d.usage & kTextureUsageRenderTarget) == 0 || d.mip_levels != 1 || d.array_length != 1) return {};
    std::optional<std::uint32_t> halvings;
    for (std::uint32_t h = 0; h <= kHalvings && !halvings; ++h) {
        if (Divides(d.width, screen.width, h) && Divides(d.height, screen.height, h)) halvings = h;
    }
    if (!halvings) return {};
    if ((d.usage & kTextureUsageShaderWrite) != 0 && FewChannels(d.pixel_format)) return {TargetFit::kWritten, {}};
    if (d.storage != StorageMode::kPrivate && d.storage != StorageMode::kMemoryless) return {TargetFit::kReadable, {}};
    return {
        TargetFit::kScaled,
        {Halve(ScaleScreen(screen.width, percent), *halvings), Halve(ScaleScreen(screen.height, percent), *halvings)}};
}

std::optional<VkExtent2D> ScaledTargetSize(const TextureDescriptor& descriptor) {
    const std::uint64_t screen = g_screen.load(std::memory_order_relaxed);
    const ScaledTarget fit =
        FitTarget(descriptor, {static_cast<std::uint32_t>(screen >> 32), static_cast<std::uint32_t>(screen)},
                  g_percent.load(std::memory_order_relaxed));
    if (fit.fit == TargetFit::kReadable && !g_told_readable.exchange(true)) {
        std::fprintf(stderr, "[upscale] a %ux%u render target the CPU can read (storage %llu) stays at full size\n",
                     descriptor.width, descriptor.height, static_cast<unsigned long long>(descriptor.storage));
    }
    if (fit.fit == TargetFit::kWritten && g_told_written.fetch_add(1, std::memory_order_relaxed) < 4) {
        std::fprintf(stderr, "[upscale] a %ux%u render target shaders write (usage %llu) stays at full size\n",
                     descriptor.width, descriptor.height, static_cast<unsigned long long>(descriptor.usage));
    }
    if (fit.fit != TargetFit::kScaled) return std::nullopt;
    return fit.size;
}

TextureRegion MadeRegion(const Texture& texture, TextureRegion region) {
    if (!texture.scaled()) return region;
    const VkExtent3D level = texture.LevelExtent(region.level);
    const auto axis = [](std::int32_t& origin, std::uint32_t& size, std::uint32_t asked, std::uint32_t made,
                         std::uint32_t limit) {
        const std::uint64_t start = static_cast<std::uint64_t>(std::max(origin, 0)) * made / asked;
        const std::uint64_t end = ((static_cast<std::uint64_t>(std::max(origin, 0)) + size) * made + asked - 1) / asked;
        origin = static_cast<std::int32_t>(std::min<std::uint64_t>(start, limit));
        size = static_cast<std::uint32_t>(std::min<std::uint64_t>(end, limit) - static_cast<std::uint64_t>(origin));
    };
    const std::uint32_t shift = region.level;
    axis(region.origin.x, region.size.width, std::max(texture.asked().width >> shift, 1U), level.width, level.width);
    axis(region.origin.y, region.size.height, std::max(texture.asked().height >> shift, 1U), level.height,
         level.height);
    return region;
}

void NoteScreenSize(std::uint32_t width, std::uint32_t height) {
    g_screen.store((static_cast<std::uint64_t>(width) << 32) | height, std::memory_order_relaxed);
}

void LoadScaledShaders(const std::filesystem::path& pack) {
    const std::span<const std::byte> data = MapFile(pack);
    const auto load = [&](std::span<const std::string_view> names, air::Stage stage, const char* what) {
        const Result<std::vector<PackShader>> shaders = ReadShaderPack(data, names);
        std::vector<std::uint64_t> fingerprints;
        if (shaders) {
            for (const PackShader& shader : *shaders) {
                const Result<std::vector<air::LibraryFunction>> functions = air::ReadMetallib(shader.metallib);
                if (!functions) continue;
                for (const air::LibraryFunction& function : *functions) {
                    if (function.stage == stage) fingerprints.push_back(BitcodeFingerprint(function.bitcode));
                }
            }
        }
        if (fingerprints.empty()) {
            std::fprintf(stderr,
                         "[upscale] %s has none of the %s shaders Nightcap knows; %s may draw wrong below 100%%\n",
                         pack.c_str(), what, what);
        }
        std::ranges::sort(fingerprints);
        const auto [first, last] = std::ranges::unique(fingerprints);
        fingerprints.erase(first, last);
        return fingerprints;
    };
    g_ao_fingerprints = load(kAoShaders, air::Stage::kKernel, "AO");
    g_ao_step_fingerprints = load(kAoStepShaders, air::Stage::kFragment, "AO");
    g_ao_skip_fingerprints = load(kAoSkipShaders, air::Stage::kFragment, "AO-skip");
    g_sunrays_skip_fingerprints = load(kSunRaysSkipShaders, air::Stage::kFragment, "SunRays-skip");
    g_clouds_skip_fingerprints = load(kCloudsSkipShaders, air::Stage::kFragment, "Clouds-skip");
    g_dof_skip_fingerprints = load(kDofSkipShaders, air::Stage::kFragment, "DoF-skip");
    if (!data.empty()) munmap(const_cast<std::byte*>(data.data()), data.size());
}

std::uint8_t SkipFlagsForShader(const Function& fragment) {
    const std::uint64_t fp = fragment.Fingerprint();
    std::uint8_t flags = kSkipNone;
    if (!g_ao_skip_fingerprints.empty() && std::ranges::binary_search(g_ao_skip_fingerprints, fp)) {
        flags |= kSkipAo;
    }
    if (!g_sunrays_skip_fingerprints.empty() && std::ranges::binary_search(g_sunrays_skip_fingerprints, fp)) {
        flags |= kSkipSunRays;
    }
    if (!g_clouds_skip_fingerprints.empty() && std::ranges::binary_search(g_clouds_skip_fingerprints, fp)) {
        flags |= kSkipClouds;
    }
    if (!g_dof_skip_fingerprints.empty() && std::ranges::binary_search(g_dof_skip_fingerprints, fp)) {
        flags |= kSkipDof;
    }
    return flags;
}

std::optional<std::uint32_t> AoStepsSlot(const Function& fragment, const air::EntryPoint& entry) {
    if (g_ao_step_fingerprints.empty() || !std::ranges::binary_search(g_ao_step_fingerprints, fragment.Fingerprint())) {
        return std::nullopt;
    }
    for (const air::Argument& argument : entry.arguments) {
        if (argument.kind == air::Argument::Kind::kBuffer && argument.type_name == kAoParamsType &&
            argument.buffer_size >= kSsaoParamsAt + 2 * sizeof(float) && argument.index < kBufferSlots) {
            return argument.index;
        }
    }
    return std::nullopt;
}

void ScaleAoSteps(const StageBindings& fragment, std::uint32_t slot, std::span<const AoSize> sizes) {
    if (sizes.empty()) return;
    const StageBindings::BufferBinding& bound = fragment.buffers[slot];
    constexpr std::size_t kEnd = kSsaoParamsAt + 2 * sizeof(float);
    if (bound.buffer == nullptr || bound.offset + kEnd > bound.buffer->length()) return;
    auto* const contents = static_cast<std::byte*>(bound.buffer->contents());
    if (contents == nullptr) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) {
            std::fputs("[upscale] the AO constants are in GPU-only memory; AO may band below 100%\n", stderr);
        }
        return;
    }
    std::byte* const block = contents + bound.offset;
    const std::lock_guard guard(g_ao_lock);
    bool fitted = false;
    for (const std::size_t at : {kTextureStepAt, kSsaoParamsAt}) {
        for (std::size_t axis = 0; axis < 2; ++axis) {
            std::byte* const step = block + at + axis * sizeof(float);
            float now = 0.0F;
            std::memcpy(&now, step, sizeof now);
            // Still what Nightcap wrote: the value alone can't say, as at 50% one image's made size is the next's
            // asked.
            if (const auto written = g_ao_written.find(step); written != g_ao_written.end() && written->second == now) {
                continue;
            }
            for (const AoSize& size : sizes) {
                const auto asked = static_cast<float>(axis == 0 ? size.asked.width : size.asked.height);
                if (std::abs(now * asked - 1.0F) > 1e-3F) continue;
                const float made = 1.0F / static_cast<float>(axis == 0 ? size.made.width : size.made.height);
                std::memcpy(step, &made, sizeof made);
                if (g_ao_written.size() >= kMostAoWritten) g_ao_written.clear();
                g_ao_written[step] = made;
                fitted = true;
                break;
            }
        }
    }
    if (fitted) bound.buffer->Modified(bound.offset + kTextureStepAt, kEnd - kTextureStepAt);
}

std::optional<AoSlots> AoUpsampleSlots(const Function& kernel, const air::EntryPoint& entry) {
    if (g_ao_fingerprints.empty() || !std::ranges::binary_search(g_ao_fingerprints, kernel.Fingerprint())) {
        return std::nullopt;
    }
    std::optional<std::uint32_t> constants;
    std::optional<std::uint32_t> output;
    for (const air::Argument& argument : entry.arguments) {
        if (argument.kind == air::Argument::Kind::kBuffer && argument.type_name == kAoParamsType &&
            argument.buffer_size >= kSsaoParamsAt + 4 * sizeof(float) && argument.index < kBufferSlots) {
            constants = argument.index;
        }
        if (argument.kind == air::Argument::Kind::kTexture && air::IsStorage(argument.access) &&
            argument.index < kTextureSlots) {
            output = argument.index;
        }
    }
    if (!constants || !output) return std::nullopt;
    return AoSlots{*constants, *output};
}

void ScaleAoSize(const StageBindings& kernel, std::uint32_t slot, VkExtent2D asked, VkExtent2D made) {
    if ((asked.width == made.width && asked.height == made.height) || made.width == 0 || made.height == 0) return;
    const StageBindings::BufferBinding& bound = kernel.buffers[slot];
    constexpr std::size_t kBytes = 4 * sizeof(float);
    if (bound.buffer == nullptr || bound.offset + kSsaoParamsAt + kBytes > bound.buffer->length()) return;
    auto* const contents = static_cast<std::byte*>(bound.buffer->contents());
    if (contents == nullptr) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) {
            std::fputs("[upscale] the AO constants are in GPU-only memory; AO may draw wrong below 100%\n", stderr);
        }
        return;
    }
    std::byte* const params = contents + bound.offset + kSsaoParamsAt;
    const std::lock_guard guard(g_ao_lock);
    bool fitted = false;
    for (std::size_t pair = 0; pair < 2; ++pair) {
        std::byte* const at = params + pair * 2 * sizeof(float);
        const Fit fits[2] = {
            FitInverseSize(at, 1.0F, asked.width, made.width),
            FitInverseSize(at + sizeof(float), 1.0F, asked.height, made.height)};
        TellUnfitted(fits, at, "the AO upsampler's SSAOParams", 1.0F, asked);
        fitted = fitted || fits[0] == Fit::kFitted || fits[1] == Fit::kFitted;
    }
    if (fitted) bound.buffer->Modified(bound.offset + kSsaoParamsAt, kBytes);
}

std::array<std::uint32_t, 3> ScaledGroups(const std::array<std::uint32_t, 3>& groups,
                                          const std::array<std::uint32_t, 3>& threads_per_group, VkExtent2D asked,
                                          VkExtent2D made) {
    const auto fit = [](std::uint32_t count, std::uint32_t size, std::uint32_t asked_side, std::uint32_t made_side) {
        if (size == 0 || asked_side == 0 || made_side >= asked_side) return count;
        const std::uint64_t threads = static_cast<std::uint64_t>(count) * size * made_side / asked_side;
        return std::max<std::uint32_t>(1, static_cast<std::uint32_t>((threads + size - 1) / size));
    };
    return {
        fit(groups[0], threads_per_group[0], asked.width, made.width),
        fit(groups[1], threads_per_group[1], asked.height, made.height), groups[2]};
}

int SceneRenderScale() { return g_percent.load(std::memory_order_relaxed); }

void SetSceneRenderScale(int percent) { g_percent.store(std::clamp(percent, 1, 100), std::memory_order_relaxed); }

}
