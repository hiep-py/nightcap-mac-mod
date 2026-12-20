// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "gpu_timing.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "hd530_mods.h"
#include "nightcap/graphics/pacing.h"
#include "nightcap/metal/upscale.h"
#include "render_scale.h"

namespace nightcap::metal::gpu_timing {
namespace {

double ReportSeconds() {
    static const double seconds = [] {
        const char* value = std::getenv("NIGHTCAP_GPU_REPORT");
        return value != nullptr ? std::strtod(value, nullptr) : 0.0;
    }();
    return seconds;
}

struct Clock {
    double ns_per_tick = 0.0;
    std::uint64_t mask = 0;
};

// Zero ns_per_tick: the queue writes no timestamps.
const Clock& ClockOf(const graphics::VulkanDevice& device) {
    static const Clock clock = [&device] {
        Clock out;
        std::uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device.physical_device(), &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(device.physical_device(), &count, families.data());
        const std::uint32_t bits =
            device.queue_family() < count ? families[device.queue_family()].timestampValidBits : 0;
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(device.physical_device(), &properties);
        if (bits != 0) {
            out.ns_per_tick = static_cast<double>(properties.limits.timestampPeriod);
            out.mask = bits >= 64 ? ~0ULL : (1ULL << bits) - 1;
        }
        std::fprintf(stderr, "[gpu] timing %s\n", bits != 0 ? "on" : "off: the queue writes no timestamps");
        return out;
    }();
    return clock;
}

struct Totals {
    std::mutex lock;
    double ns_per_tick = 0.0;
    std::uint64_t mask = 0;
    std::uint64_t since_ns = 0;
    double busy_ns = 0.0;
    double upscale_ns = 0.0;
    double worst_upscale_ns = 0.0;
    std::uint64_t upscales = 0;
    std::uint64_t buffers = 0;
    std::uint64_t frames = 0;
    double drs_ema_ms = 0.0;
    std::uint64_t drs_frames = 0;
};

Totals& Sums() {
    static auto* const totals = new Totals;
    return *totals;
}

void Report(Totals& t, std::uint64_t now_ns) {
    const double seconds = static_cast<double>(now_ns - t.since_ns) / 1e9;
    const double frames = static_cast<double>(t.frames == 0 ? 1 : t.frames);
    std::fprintf(stderr, "[gpu] %.0fs: %llu frames (%.1f fps), GPU busy %.2f ms per frame (%.0f%%)\n", seconds,
                 static_cast<unsigned long long>(t.frames), static_cast<double>(t.frames) / seconds,
                 t.busy_ns / frames / 1e6, 100.0 * t.busy_ns / (seconds * 1e9));
    if (t.upscales != 0) {
        std::fprintf(stderr, "[gpu]   %s %.3f ms per run, %.3f ms worst, %llu runs\n", SceneEffectName(),
                     t.upscale_ns / static_cast<double>(t.upscales) / 1e6, t.worst_upscale_ns / 1e6,
                     static_cast<unsigned long long>(t.upscales));
    }
    t.since_ns = now_ns;
    t.busy_ns = t.upscale_ns = t.worst_upscale_ns = 0.0;
    t.upscales = t.buffers = t.frames = 0;
}

}

VkQueryPool MakePool(const graphics::VulkanDevice& device) {
    if (ReportSeconds() <= 0.0 && !GetHd530Mods().drs_enabled) return VK_NULL_HANDLE;
    const Clock& clock = ClockOf(device);
    if (clock.ns_per_tick == 0.0) return VK_NULL_HANDLE;
    {
        Totals& t = Sums();
        const std::lock_guard guard(t.lock);
        t.ns_per_tick = clock.ns_per_tick;
        t.mask = clock.mask;
        if (t.since_ns == 0) t.since_ns = graphics::pacing::Now();
    }
    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = kMarks;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (vkCreateQueryPool(device.device(), &info, nullptr, &pool) != VK_SUCCESS) return VK_NULL_HANDLE;
    return pool;
}

VkQueryPool MakeStamps(const graphics::VulkanDevice& device, VkCommandBuffer commands, std::uint32_t count) {
    if (ClockOf(device).ns_per_tick == 0.0) return VK_NULL_HANDLE;
    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = count;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (vkCreateQueryPool(device.device(), &info, nullptr, &pool) != VK_SUCCESS) return VK_NULL_HANDLE;
    vkCmdResetQueryPool(commands, pool, 0, count);
    return pool;
}

void Stamp(VkCommandBuffer commands, VkQueryPool pool, std::uint32_t index) {
    vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, index);
}

double Milliseconds(const graphics::VulkanDevice& device, std::uint64_t start, std::uint64_t end) {
    const Clock& clock = ClockOf(device);
    return static_cast<double>((end - start) & clock.mask) * clock.ns_per_tick / 1e6;
}

void Begin(VkCommandBuffer commands, VkQueryPool pool) {
    if (pool == VK_NULL_HANDLE) return;
    vkCmdResetQueryPool(commands, pool, 0, kMarks);
    Write(commands, pool, kBufferStart);
}

void Write(VkCommandBuffer commands, VkQueryPool pool, Mark mark) {
    if (pool == VK_NULL_HANDLE) return;
    // The upscale's start waits for the work before it, or it would count
    // that work's tail; only the buffer's start can be taken at once.
    vkCmdWriteTimestamp2(
        commands, mark == kBufferStart ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        pool, mark);
}

void Collect(VkDevice device, VkQueryPool pool, bool frame) {
    if (pool == VK_NULL_HANDLE) return;
    // Pairs of value and availability; a mark never written stays unavailable.
    std::array<std::uint64_t, kMarks * 2> results{};
    const VkResult result =
        vkGetQueryPoolResults(device, pool, 0, kMarks, sizeof results, results.data(), 2 * sizeof(std::uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS && result != VK_NOT_READY) return;
    Totals& t = Sums();
    const std::lock_guard guard(t.lock);
    const auto span = [&](Mark start, Mark end) -> double {
        if (results[2 * start + 1] == 0 || results[2 * end + 1] == 0) return -1.0;
        const std::uint64_t ticks = (results[2 * end] - results[2 * start]) & t.mask;
        return static_cast<double>(ticks) * t.ns_per_tick;
    };
    const double busy = span(kBufferStart, kBufferEnd);
    if (busy >= 0.0) {
        t.busy_ns += busy;
        ++t.buffers;
    }
    const double upscale = span(kUpscaleStart, kUpscaleEnd);
    if (upscale >= 0.0) {
        t.upscale_ns += upscale;
        if (upscale > t.worst_upscale_ns) t.worst_upscale_ns = upscale;
        ++t.upscales;
    }
    if (frame) {
        ++t.frames;
        const Hd530Mods& mods = GetHd530Mods();
        if (mods.drs_enabled && busy >= 0.0 && upscale >= 0.0) {
            const double ms = busy / 1e6;
            t.drs_ema_ms = (t.drs_ema_ms <= 0.0) ? ms : (0.95 * t.drs_ema_ms + 0.05 * ms);
            if (++t.drs_frames >= 120) {
                t.drs_frames = 0;
                const int cur = SceneRenderScale();
                int next = cur;
                if (t.drs_ema_ms > 22.0 && cur > mods.drs_min) {
                    next = std::max(mods.drs_min, cur - 5);
                } else if (t.drs_ema_ms < 13.0 && cur < mods.drs_max) {
                    next = std::min(mods.drs_max, cur + 5);
                }
                if (next != cur) {
                    SetSceneRenderScale(next);
                    std::fprintf(stderr, "[nightcap-mod] DRS: gpu_ema=%.2fms -> next target_scale=%d%%\n", t.drs_ema_ms,
                                 next);
                }
            }
        }
    }
    if (const double report_s = ReportSeconds(); report_s > 0.0) {
        const std::uint64_t now_ns = graphics::pacing::Now();
        if (static_cast<double>(now_ns - t.since_ns) >= report_s * 1e9) Report(t, now_ns);
    }
}

}
