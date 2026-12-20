// Copyright 2026 nightcap-mac-mod
// SPDX-License-Identifier: GPL-3.0-or-later

#include "hd530_mods.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string_view>

namespace nightcap::metal {
namespace {

bool IsTruthy(const char* value) {
    if (value == nullptr || value[0] == '\0') return false;
    const std::string_view sv(value);
    return sv == "1" || sv == "true" || sv == "on" || sv == "yes" || sv == "auto";
}

bool EqualsIgnoreCase(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] + 32) : a[i];
        if (ca != b[i]) return false;
    }
    return true;
}

void ParseSkipList(const char* raw, Hd530Mods& mods, bool& any) {
    if (raw == nullptr || raw[0] == '\0') return;
    std::string_view sv(raw);
    while (!sv.empty()) {
        const std::size_t comma = sv.find(',');
        std::string_view token = comma == std::string_view::npos ? sv : sv.substr(0, comma);
        while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.remove_prefix(1);
        while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) token.remove_suffix(1);
        if (EqualsIgnoreCase(token, "ao")) {
            mods.ao_off = true;
            any = true;
        } else if (EqualsIgnoreCase(token, "sunrays")) {
            mods.skip_sunrays = true;
            any = true;
        } else if (EqualsIgnoreCase(token, "clouds")) {
            mods.skip_clouds = true;
            any = true;
        } else if (EqualsIgnoreCase(token, "dof")) {
            mods.skip_dof = true;
            any = true;
        }
        if (comma == std::string_view::npos) break;
        sv.remove_prefix(comma + 1);
    }
}

Hd530Mods ParseMods() {
    Hd530Mods mods;
    bool any = false;

    if (const char* v = std::getenv("NIGHTCAP_MOD_ANISO"); v != nullptr && v[0] != '\0') {
        const int parsed = std::atoi(v);
        if (parsed >= 2) {
            mods.aniso = std::clamp(parsed, 2, 16);
            any = true;
        }
    }

    if (const char* v = std::getenv("NIGHTCAP_MOD_MIP_BIAS"); v != nullptr && v[0] != '\0') {
        if (EqualsIgnoreCase(v, "off") || EqualsIgnoreCase(v, "0")) {
            mods.mip_bias_mode = MipBiasMode::kOff;
            any = true;
        } else if (EqualsIgnoreCase(v, "auto")) {
            mods.mip_bias_mode = MipBiasMode::kAuto;
        } else {
            char* end = nullptr;
            const float f = std::strtof(v, &end);
            if (end != v) {
                mods.mip_bias_mode = MipBiasMode::kFixed;
                mods.mip_bias_fixed = f;
                any = true;
            }
        }
    }

    if (IsTruthy(std::getenv("NIGHTCAP_MOD_DRS"))) {
        mods.drs_enabled = true;
        any = true;
    }
    if (const char* v = std::getenv("NIGHTCAP_MOD_DRS_MIN"); v != nullptr && v[0] != '\0') {
        mods.drs_min = std::clamp(std::atoi(v), 35, 95);
    }
    if (const char* v = std::getenv("NIGHTCAP_MOD_DRS_MAX"); v != nullptr && v[0] != '\0') {
        mods.drs_max = std::clamp(std::atoi(v), mods.drs_min, 100);
    }

    if (const char* v = std::getenv("NIGHTCAP_MOD_AO"); v != nullptr && v[0] != '\0') {
        if (EqualsIgnoreCase(v, "off") || EqualsIgnoreCase(v, "0") || EqualsIgnoreCase(v, "false")) {
            mods.ao_off = true;
            any = true;
        }
    }

    ParseSkipList(std::getenv("NIGHTCAP_MOD_SKIP"), mods, any);

    if (const char* v = std::getenv("NIGHTCAP_MOD_SHADOW_SCALE"); v != nullptr && v[0] != '\0') {
        const int parsed = std::atoi(v);
        if (parsed >= 25 && parsed < 100) {
            mods.shadow_scale = parsed;
            any = true;
        }
    }
    if (const char* v = std::getenv("NIGHTCAP_MOD_SHADOW_RATE"); v != nullptr && v[0] != '\0') {
        const int parsed = std::atoi(v);
        if (parsed >= 2) {
            mods.shadow_rate = std::clamp(parsed, 1, 4);
            any = true;
        }
    }

    if (IsTruthy(std::getenv("NIGHTCAP_MOD_UMA"))) {
        mods.uma_zero_copy = true;
        any = true;
    }

    if (IsTruthy(std::getenv("NIGHTCAP_MOD_PIPELINE_CACHE"))) {
        mods.pipeline_cache = true;
        any = true;
    }
    if (IsTruthy(std::getenv("NIGHTCAP_MOD_SPIRV_CACHE"))) {
        mods.spirv_cache = true;
        any = true;
    }
    if (IsTruthy(std::getenv("NIGHTCAP_MOD_SGSR2_FAST"))) {
        mods.sgsr2_fast = true;
        any = true;
    }
    if (IsTruthy(std::getenv("NIGHTCAP_MOD_FAST_UPSCALE"))) {
        mods.fast_upscale = true;
        any = true;
    }
    if (IsTruthy(std::getenv("NIGHTCAP_MOD_FRAMEGEN"))) {
        mods.framegen = true;
        any = true;
    }
    if (const char* v = std::getenv("NIGHTCAP_MOD_FG_MODE"); v != nullptr && v[0] != '\0') {
        if (EqualsIgnoreCase(v, "spacewarp") || EqualsIgnoreCase(v, "warp") || EqualsIgnoreCase(v, "vr")) {
            mods.fg_mode = Hd530Mods::FgMode::kSpaceWarp;
        } else if (EqualsIgnoreCase(v, "3x") || EqualsIgnoreCase(v, "multi") || EqualsIgnoreCase(v, "mfg")) {
            mods.fg_mode = Hd530Mods::FgMode::kMulti3x;
        } else if (EqualsIgnoreCase(v, "4x") || EqualsIgnoreCase(v, "auto") || EqualsIgnoreCase(v, "auto60")) {
            mods.fg_mode = Hd530Mods::FgMode::kAuto4x;
        } else {
            mods.fg_mode = Hd530Mods::FgMode::kDlss;
        }
    }
    if (IsTruthy(std::getenv("NIGHTCAP_MOD_FG_SPLIT"))) {
        mods.fg_split = true;
    }
    if (IsTruthy(std::getenv("NIGHTCAP_MOD_FG_SHARP"))) {
        mods.fg_sharp = true;
    }

    if (any) {
        const char* bias_label = mods.mip_bias_mode == MipBiasMode::kAuto ? "auto"
                                 : mods.mip_bias_mode == MipBiasMode::kOff ? "off"
                                                                           : "fixed";
        const char* fg_label = !mods.framegen ? "off"
                               : mods.fg_mode == Hd530Mods::FgMode::kSpaceWarp ? "spacewarp"
                               : mods.fg_mode == Hd530Mods::FgMode::kMulti3x   ? "3x"
                               : mods.fg_mode == Hd530Mods::FgMode::kAuto4x    ? "4x"
                                                                               : "dlss";
        std::fprintf(stderr,
                     "[nightcap-mod] active: aniso=%dx mip_bias=%s drs=%s(%d-%d%%) shadow=%d%%(1/%d) uma=%s "
                     "pcache=%s spvcache=%s sgsr2_fast=%s fast_up=%s fg=%s(split=%s,sharp=%s) skip=[%s%s%s%s]\n",
                     mods.aniso, bias_label, mods.drs_enabled ? "on" : "off", mods.drs_min, mods.drs_max,
                     mods.shadow_scale, mods.shadow_rate, mods.uma_zero_copy ? "auto" : "off",
                     mods.pipeline_cache ? "on" : "off", mods.spirv_cache ? "on" : "off",
                     mods.sgsr2_fast ? "on" : "off", mods.fast_upscale ? "on" : "off",
                     fg_label, mods.fg_split ? "on" : "off", mods.fg_sharp ? "on" : "off",
                     mods.ao_off ? "ao " : "", mods.skip_sunrays ? "sunrays " : "",
                     mods.skip_clouds ? "clouds " : "", mods.skip_dof ? "dof" : "");
    }
    return mods;
}

std::mutex g_fg_camera_lock;
FrameGenCamera g_fg_camera;
std::atomic<std::uint64_t> g_shadow_frame{0};

}  // namespace

std::uint64_t ShadowFrameCounter() {
    return g_shadow_frame.load(std::memory_order_relaxed);
}

void AdvanceShadowFrame() {
    g_shadow_frame.fetch_add(1, std::memory_order_relaxed);
}

void PublishFrameGenScene(FrameGenCamera packet) {
    const std::lock_guard guard(g_fg_camera_lock);
    g_fg_camera = std::move(packet);
    g_fg_camera.valid = true;
}

void PublishFrameGenCamera(const std::array<float, 16>& clip_to_previous, bool reset) {
    FrameGenCamera pkt;
    pkt.clip_to_previous = clip_to_previous;
    pkt.reset = reset;
    PublishFrameGenScene(std::move(pkt));
}

FrameGenCamera TakeFrameGenCamera() {
    const std::lock_guard guard(g_fg_camera_lock);
    FrameGenCamera out = std::move(g_fg_camera);
    g_fg_camera = {};
    return out;
}

const Hd530Mods& GetHd530Mods() {
    static const Hd530Mods mods = ParseMods();
    return mods;
}

}  // namespace nightcap::metal
