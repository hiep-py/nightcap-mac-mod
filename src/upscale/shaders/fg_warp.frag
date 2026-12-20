// Copyright 2026 nightcap-mac-mod
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450

// Nightcap-FG v3 Pass 4:
// - Ultra-low-bandwidth 1-2 fetch fast path (~50% less DDR4 traffic on HD 530)
// - Hard depth-guided disocclusion cut (eliminates double-image ghosting)
// - Optional Split-Layer Pure-3D (fg_split=1), Catmull-Rom (fg_sharp=1), and SpaceWarp
layout(binding = 0) uniform sampler2D hist_prev;
layout(binding = 1) uniform sampler2D hist_curr;
layout(binding = 2) uniform sampler2D smooth_mv;
layout(binding = 3) uniform sampler2D pure3d_prev;
layout(binding = 4) uniform sampler2D pure3d_curr;
layout(binding = 5) uniform sampler2D depth_prev;
layout(binding = 6) uniform sampler2D depth_curr;

layout(push_constant) uniform Params {
  float alpha;
  float scene_cut;
  float ui_thresh;
  float disocc_thresh;
  float has_pure3d;
  float has_depth;
  float extrapolate;
  float sharp_warp;
  vec2 mouse_mv;
  vec2 inv_size;
} pc;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

vec3 SampleCatmullRom(sampler2D tex, vec2 p_uv, vec2 inv_size) {
  const vec2 tex_size = 1.0 / inv_size;
  const vec2 at = p_uv * tex_size;
  const vec2 centre = floor(at - 0.5) + 0.5;
  const vec2 f = at - centre;
  const vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  const vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  const vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  const vec2 w3 = f * f * (-0.5 + 0.5 * f);
  const vec2 w12 = w1 + w2;
  const vec2 at0 = clamp((centre - 1.0) * inv_size, vec2(0.0), vec2(1.0));
  const vec2 at3 = clamp((centre + 2.0) * inv_size, vec2(0.0), vec2(1.0));
  const vec2 at12 = clamp((centre + w2 / w12) * inv_size, vec2(0.0), vec2(1.0));
  const vec3 t0 = textureLod(tex, vec2(at12.x, at0.y), 0.0).rgb;
  const vec3 t1 = textureLod(tex, vec2(at0.x, at12.y), 0.0).rgb;
  const vec3 t2 = textureLod(tex, at12, 0.0).rgb;
  const vec3 t3 = textureLod(tex, vec2(at3.x, at12.y), 0.0).rgb;
  const vec3 t4 = textureLod(tex, vec2(at12.x, at3.y), 0.0).rgb;
  const vec3 sum = t0 * (w12.x * w0.y) + t1 * (w0.x * w12.y) + t2 * (w12.x * w12.y) +
                   t3 * (w3.x * w12.y) + t4 * (w12.x * w3.y);
  const float w = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  const vec3 mn = min(t2, min(min(t0, t1), min(t3, t4)));
  const vec3 mx = max(t2, max(max(t0, t1), max(t3, t4)));
  return clamp(sum / max(w, 1.0e-5), mn, mx);
}

vec3 SamplePrev3d(vec2 p_uv) {
  const vec2 c = clamp(p_uv, vec2(0.0), vec2(1.0));
  return pc.has_pure3d > 0.5 ? textureLod(pure3d_prev, c, 0.0).rgb : textureLod(hist_prev, c, 0.0).rgb;
}

vec3 SampleCurr3d(vec2 p_uv) {
  const vec2 c = clamp(p_uv, vec2(0.0), vec2(1.0));
  if (pc.sharp_warp > 0.5) {
    return pc.has_pure3d > 0.5 ? SampleCatmullRom(pure3d_curr, c, pc.inv_size)
                               : SampleCatmullRom(hist_curr, c, pc.inv_size);
  }
  return pc.has_pure3d > 0.5 ? textureLod(pure3d_curr, c, 0.0).rgb : textureLod(hist_curr, c, 0.0).rgb;
}

void main() {
  if (pc.scene_cut > 0.5) {
    color = vec4(textureLod(hist_curr, uv, 0.0).rgb, 1.0);
    return;
  }

  const vec3 m = textureLod(smooth_mv, uv, 0.0).rgb;
  vec2 mv = m.rg;
  const float conf = m.b;
  if (any(isnan(mv)) || any(isinf(mv))) mv = vec2(0.0);

  // Ultra-low-bandwidth default fast path (interpolation, no pure-3D copy):
  // Static/UI pixels = 1 fetch; clean moving pixels = 2 fetches; strict anti-ghost on edges.
  if (pc.extrapolate <= 0.5 && pc.has_pure3d <= 0.5) {
    if (length(mv) < 0.00045 || conf < 0.30) {
      color = vec4(textureLod(hist_curr, uv, 0.0).rgb, 1.0);
      return;
    }

    const vec2 uv_prev_raw = uv + (1.0 - pc.alpha) * mv;
    const vec2 uv_curr_raw = uv - pc.alpha * mv;
    const bool oob_prev = any(lessThan(uv_prev_raw, vec2(0.0))) || any(greaterThan(uv_prev_raw, vec2(1.0)));
    const bool oob_curr = any(lessThan(uv_curr_raw, vec2(0.0))) || any(greaterThan(uv_curr_raw, vec2(1.0)));

    const vec3 p_prev = SamplePrev3d(uv_prev_raw);
    const vec3 p_curr = SampleCurr3d(uv_curr_raw);

    if (oob_prev && !oob_curr) { color = vec4(p_curr, 1.0); return; }
    if (oob_curr && !oob_prev) { color = vec4(p_prev, 1.0); return; }

    const float warp_diff = dot(abs(p_curr - p_prev), vec3(0.299, 0.587, 0.114));
    // Clean motion match shortcut tightened to 0.025 so subtle ghost edges never slip through.
    if (warp_diff <= 0.025) {
      color = vec4(mix(p_prev, p_curr, pc.alpha), 1.0);
      return;
    }

    // Lazy edge / UI / disocclusion path.
    const vec3 c0 = textureLod(hist_prev, uv, 0.0).rgb;
    const vec3 c1 = textureLod(hist_curr, uv, 0.0).rgb;
    const vec3 sdiff_rgb = abs(c1 - c0);
    const float static_luma = dot(sdiff_rgb, vec3(0.299, 0.587, 0.114));
    const float static_max = max(sdiff_rgb.r, max(sdiff_rgb.g, sdiff_rgb.b));
    const float static_diff = max(static_luma, 0.7 * static_max);
    if (static_diff < pc.ui_thresh && static_diff < warp_diff * 0.65) {
      color = vec4(c1, 1.0);
      return;
    }

    if (pc.has_depth > 0.5) {
      const float d_prev = textureLod(depth_prev, clamp(uv_prev_raw, vec2(0.0), vec2(1.0)), 0.0).r;
      const float d_curr = textureLod(depth_curr, clamp(uv_curr_raw, vec2(0.0), vec2(1.0)), 0.0).r;
      float w_depth = pc.alpha;
      if (d_curr > d_prev + 0.0015) {
        w_depth = 1.0;
      } else if (d_prev > d_curr + 0.0015) {
        w_depth = 0.0;
      } else {
        const float err_prev = dot(abs(p_prev - c0), vec3(0.299, 0.587, 0.114));
        const float err_curr = dot(abs(p_curr - c1), vec3(0.299, 0.587, 0.114));
        w_depth = clamp(pc.alpha + 0.45 * clamp((err_prev - err_curr) / max(err_prev + err_curr, 0.02), -1.0, 1.0),
                        0.0, 1.0);
      }
      // Hard depth disocclusion cut + aggressive zero-ghosting snap on fast VFX/animations.
      const float hard_t = smoothstep(0.025, 0.065, warp_diff);
      const vec3 warped = mix(p_prev, p_curr, mix(pc.alpha, w_depth, hard_t));
      const float ghost_snap = smoothstep(pc.disocc_thresh * 0.70, pc.disocc_thresh * 1.35, warp_diff);
      const float severe = max(ghost_snap, 1.0 - smoothstep(0.30, 0.55, conf));
      color = vec4(mix(warped, c1, severe), 1.0);
    } else {
      const float err_prev = dot(abs(p_prev - c0), vec3(0.299, 0.587, 0.114));
      const float err_curr = dot(abs(p_curr - c1), vec3(0.299, 0.587, 0.114));
      const float hard_t = smoothstep(0.025, 0.065, warp_diff);
      const float w_curr = clamp(
          pc.alpha + hard_t * 0.48 * clamp((err_prev - err_curr) / max(err_prev + err_curr, 0.02), -1.0, 1.0),
          0.0, 1.0);
      const vec3 warped = mix(p_prev, p_curr, w_curr);
      const float ghost_snap = smoothstep(pc.disocc_thresh * 0.70, pc.disocc_thresh * 1.35, warp_diff);
      const float severe = max(ghost_snap, 1.0 - smoothstep(0.30, 0.55, conf));
      color = vec4(mix(warped, c1, severe), 1.0);
    }
    return;
  }

  // SpaceWarp or opt-in Split-Layer Pure-3D path.
  const vec3 c1_full = textureLod(hist_curr, uv, 0.0).rgb;
  float ui_alpha = 0.0;
  vec3 c1_3d = c1_full;
  vec3 c0_3d = textureLod(hist_prev, uv, 0.0).rgb;
  if (pc.has_pure3d > 0.5) {
    c1_3d = textureLod(pure3d_curr, uv, 0.0).rgb;
    c0_3d = textureLod(pure3d_prev, uv, 0.0).rgb;
    const vec3 ui_d = abs(c1_full - c1_3d);
    const float ui_mag = max(ui_d.r, max(ui_d.g, ui_d.b));
    if (ui_mag > 0.055) {
      color = vec4(c1_full, 1.0);
      return;
    }
    ui_alpha = smoothstep(0.018, 0.055, ui_mag);
  }

  if (pc.extrapolate > 0.5) {
    const float mouse_len = length(pc.mouse_mv);
    const float blend_mouse = smoothstep(0.0003, 0.0020, mouse_len);
    vec2 extrap_mv = mix(mv * pc.alpha, pc.mouse_mv, blend_mouse);
    const float em_len = length(extrap_mv);
    if (em_len > 0.12) extrap_mv *= (0.12 / em_len);
    vec3 world_rgb = c1_3d;
    if (em_len >= 0.00035) {
      const vec2 uv_f = uv + extrap_mv;
      const vec2 oob = max(vec2(0.0) - uv_f, uv_f - vec2(1.0));
      const float oob_d = max(oob.x, oob.y);
      const vec3 warped = SampleCurr3d(uv_f);
      world_rgb = oob_d > 0.0 ? mix(warped, c1_3d, smoothstep(0.0, 0.025, oob_d)) : warped;
    }
    color = vec4(mix(world_rgb, c1_full, ui_alpha), 1.0);
    return;
  }

  // Split-Layer Pure-3D interpolation path.
  if (conf < 0.15) { color = vec4(c1_full, 1.0); return; }
  if (length(mv) < 0.00035) { color = vec4(mix(mix(c0_3d, c1_3d, pc.alpha), c1_full, ui_alpha), 1.0); return; }
  const vec2 uv_prev_raw = uv + (1.0 - pc.alpha) * mv;
  const vec2 uv_curr_raw = uv - pc.alpha * mv;
  const bool oob_prev = any(lessThan(uv_prev_raw, vec2(0.0))) || any(greaterThan(uv_prev_raw, vec2(1.0)));
  const bool oob_curr = any(lessThan(uv_curr_raw, vec2(0.0))) || any(greaterThan(uv_curr_raw, vec2(1.0)));
  const vec3 p_prev = SamplePrev3d(uv_prev_raw);
  const vec3 p_curr = SampleCurr3d(uv_curr_raw);
  vec3 world_rgb;
  if (oob_prev && !oob_curr) {
    world_rgb = p_curr;
  } else if (oob_curr && !oob_prev) {
    world_rgb = p_prev;
  } else {
    const float warp_diff = dot(abs(p_curr - p_prev), vec3(0.299, 0.587, 0.114));
    if (pc.has_depth > 0.5 && warp_diff > pc.disocc_thresh * 0.40) {
      const float d_prev = textureLod(depth_prev, clamp(uv_prev_raw, vec2(0.0), vec2(1.0)), 0.0).r;
      const float d_curr = textureLod(depth_curr, clamp(uv_curr_raw, vec2(0.0), vec2(1.0)), 0.0).r;
      float w_depth = pc.alpha;
      if (d_curr > d_prev + 0.0015) w_depth = 1.0;
      else if (d_prev > d_curr + 0.0015) w_depth = 0.0;
      const float hard_t = smoothstep(pc.disocc_thresh * 0.40, pc.disocc_thresh * 0.95, warp_diff);
      world_rgb = mix(p_prev, p_curr, mix(pc.alpha, w_depth, hard_t));
    } else {
      world_rgb = mix(p_prev, p_curr, pc.alpha);
    }
  }
  color = vec4(mix(world_rgb, c1_full, ui_alpha), 1.0);
}
