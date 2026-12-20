// Copyright 2026 nightcap-mac-mod
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_BASE_FG_MOUSE_H_
#define NIGHTCAP_BASE_FG_MOUSE_H_

#include <atomic>
#include <cmath>
#include <cstdint>
#include <utility>

namespace nightcap::fg_mouse {

inline constexpr float kScale = 1024.0F;

inline std::atomic<std::int64_t> g_cal_dx{0};
inline std::atomic<std::int64_t> g_cal_dy{0};
inline std::atomic<std::int64_t> g_live_dx{0};
inline std::atomic<std::int64_t> g_live_dy{0};
inline std::atomic<bool> g_camera_drag{false};

inline void AddDelta(float dx, float dy, bool camera_drag) {
    g_camera_drag.store(camera_drag, std::memory_order_relaxed);
    if (!camera_drag) return;
    const auto ix = static_cast<std::int64_t>(std::llround(dx * kScale));
    const auto iy = static_cast<std::int64_t>(std::llround(dy * kScale));
    if (ix != 0) {
        g_cal_dx.fetch_add(ix, std::memory_order_relaxed);
        g_live_dx.fetch_add(ix, std::memory_order_relaxed);
    }
    if (iy != 0) {
        g_cal_dy.fetch_add(iy, std::memory_order_relaxed);
        g_live_dy.fetch_add(iy, std::memory_order_relaxed);
    }
}

inline std::pair<float, float> TakeCalDelta() {
    const std::int64_t ix = g_cal_dx.exchange(0, std::memory_order_relaxed);
    const std::int64_t iy = g_cal_dy.exchange(0, std::memory_order_relaxed);
    return {static_cast<float>(ix) / kScale, static_cast<float>(iy) / kScale};
}

inline void ResetLiveDelta() {
    g_live_dx.store(0, std::memory_order_relaxed);
    g_live_dy.store(0, std::memory_order_relaxed);
}

inline std::pair<float, float> TakeLiveDelta() {
    const std::int64_t ix = g_live_dx.exchange(0, std::memory_order_relaxed);
    const std::int64_t iy = g_live_dy.exchange(0, std::memory_order_relaxed);
    return {static_cast<float>(ix) / kScale, static_cast<float>(iy) / kScale};
}

inline bool CameraDragActive() {
    return g_camera_drag.load(std::memory_order_relaxed);
}

}  // namespace nightcap::fg_mouse

#endif
