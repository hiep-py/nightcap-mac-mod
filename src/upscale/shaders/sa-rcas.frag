// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450

// SA-RCAS: Structure-Adaptive Robust Contrast-Adaptive Sharpening. Five
// taps, normalized SDR, one pass — extended with zero-extra-pass Shader Pack
// (Fake Soft Bloom, Depth-Aware Atmospheric Haze, Preset Color Grading,
// Vignette, and Interleaved Gradient Noise Debanding).
layout(constant_id = 0) const float kSharpness = 0.0;
layout(binding = 0) uniform sampler2D upscaled;
layout(binding = 1) uniform sampler2D scene_depth;
layout(push_constant) uniform Region {
  ivec2 used;
  float vibrance;
  float contrast;
  float deband;
  float fake_bloom;
  float haze;
  float vignette;
  float warmth;
  float shadow_lift;
  float has_depth;
  float spatial_upscale;
  float fxaa;
  float contact_ao;
  float clarity;
  float aces;
} region;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

const float kEpsilon = 1.0e-5;
const float kLobeLimit = 0.1875;

float Min3(vec3 v) { return min(v.r, min(v.g, v.b)); }
float Max3(vec3 v) { return max(v.r, max(v.g, v.b)); }
float Luma(vec3 v) { return dot(v, vec3(0.25, 0.5, 0.25)); }

vec3 At(ivec2 p, ivec2 size) {
  return clamp(texelFetch(upscaled,
      clamp(p, ivec2(0), size - 1), 0).rgb, 0.0, 1.0);
}

vec3 SampleClamp(vec2 p_uv, vec2 uv_min, vec2 uv_max) {
  return clamp(textureLod(upscaled, clamp(p_uv, uv_min, uv_max), 0.0).rgb, 0.0, 1.0);
}

float InterleavedGradientNoise(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec3 ApplyShaderPack(vec3 rgb, ivec2 p, ivec2 size) {
  // 1) 0-pass Fake Soft Bloom / Halation (4 diagonal taps at +-2 texels).
  if (region.fake_bloom > 0.0) {
    const vec3 g0 = At(p + ivec2(-2, -2), size);
    const vec3 g1 = At(p + ivec2( 2, -2), size);
    const vec3 g2 = At(p + ivec2(-2,  2), size);
    const vec3 g3 = At(p + ivec2( 2,  2), size);
    vec3 glow = max(g0 - vec3(0.80), vec3(0.0)) +
                max(g1 - vec3(0.80), vec3(0.0)) +
                max(g2 - vec3(0.80), vec3(0.0)) +
                max(g3 - vec3(0.80), vec3(0.0));
    glow *= 0.25 * region.fake_bloom * 3.0;
    rgb = clamp((rgb + glow) / (vec3(1.0) + 0.18 * glow), 0.0, 1.0);
  }

  // 2) Depth-Aware Atmospheric Haze (resolved depth is 0=near, 1=far).
  if (region.haze > 0.0 && region.has_depth > 0.5) {
    const float d = textureLod(scene_depth, uv, 0.0).r;
    // Exclude exact far-plane sky pixels (d >= 0.9999) so the sky stays crisp.
    if (d < 0.9999) {
      const float haze_t = smoothstep(0.955, 0.9992, d) * region.haze;
      const vec3 haze_color = clamp(
          vec3(0.68, 0.77, 0.90) + vec3(region.warmth * 0.6, region.warmth * 0.15, -region.warmth * 0.5),
          0.0, 1.0);
      rgb = mix(rgb, haze_color, haze_t);
    }
  }

  // 2b) 4-Tap Screen-Space Depth Contact-AO (~0.25 ms, reuses 1/4-res real depth).
  if (region.contact_ao > 0.0 && region.has_depth > 0.5) {
    const float d0 = textureLod(scene_depth, uv, 0.0).r;
    if (d0 < 0.9995 && d0 > 0.0005) {
      const float lin0 = 1.0 / max(1.0 - d0, 1.0e-4);
      const vec2 dstep = 2.5 / vec2(textureSize(scene_depth, 0));
      float occ = 0.0;
      const vec2 offs[4] = vec2[4](
          vec2(-dstep.x, -dstep.y), vec2( dstep.x, -dstep.y),
          vec2(-dstep.x,  dstep.y), vec2( dstep.x,  dstep.y));
      for (int i = 0; i < 4; ++i) {
        const float di = textureLod(scene_depth, clamp(uv + offs[i], vec2(0.0), vec2(1.0)), 0.0).r;
        const float lini = 1.0 / max(1.0 - di, 1.0e-4);
        const float diff = (lin0 - lini) / max(lin0, 1.0);
        occ += smoothstep(0.004, 0.035, diff) * (1.0 - smoothstep(0.06, 0.14, diff));
      }
      const float ao = 1.0 - clamp(occ * 0.25 * region.contact_ao, 0.0, 0.45);
      rgb *= mix(vec3(ao), vec3(1.0), 0.15 * Luma(rgb));
    }
  }

  // 3) Subtle shadow lift for dark/night presets.
  if (region.shadow_lift > 0.0) {
    const float lift = region.shadow_lift;
    rgb = clamp(rgb + lift * (vec3(1.0) - rgb) * (vec3(1.0) - rgb), 0.0, 1.0);
  }

  // 4) Color temperature warmth/coolness balance.
  if (region.warmth != 0.0) {
    const vec3 tint = vec3(1.0 + region.warmth, 1.0 + region.warmth * 0.15, 1.0 - region.warmth);
    rgb = clamp(rgb * tint, 0.0, 1.0);
  }

  // 5) Adaptive vibrance (boosts muted colors without clipping neon).
  if (region.vibrance != 0.0) {
    const float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    const float sat = Max3(rgb) - Min3(rgb);
    rgb = clamp(mix(vec3(luma), rgb, 1.0 + region.vibrance * (1.0 - sat)), 0.0, 1.0);
  }

  // 6) Subtle filmic S-curve contrast.
  if (region.contrast > 0.0) {
    const vec3 s = rgb * rgb * (3.0 - 2.0 * rgb);
    rgb = mix(rgb, s, clamp(region.contrast, 0.0, 0.5));
  }

  // 7) Gentle cinematic 4-corner vignette.
  if (region.vignette > 0.0) {
    const vec2 centered = uv * 2.0 - 1.0;
    const float vig = 1.0 - region.vignette * dot(centered, centered) * 0.5;
    rgb *= clamp(vig, 0.5, 1.0);
  }

  // 7b) Subtle ACES Filmic highlight roll-off (tames neon clipping).
  if (region.aces > 0.0) {
    const vec3 x = rgb * 1.08;
    const vec3 aces_rgb = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    rgb = mix(rgb, aces_rgb, clamp(region.aces, 0.0, 1.0));
  }

  // 8) Interleaved Gradient Noise 1/255 debanding.
  if (region.deband > 0.0) {
    const float dither = (InterleavedGradientNoise(gl_FragCoord.xy) - 0.5) / 255.0;
    rgb = clamp(rgb + vec3(dither), 0.0, 1.0);
  }

  return rgb;
}

void main() {
  const ivec2 size = region.used;
  const ivec2 p = ivec2(uv * vec2(size));
  const float strength = clamp(kSharpness, 0.0, 1.0);
  if (region.spatial_upscale > 0.5) {
    const vec2 full_size = vec2(textureSize(upscaled, 0));
    const vec2 tex_scale = vec2(size) / full_size;
    const vec2 step_uv = 1.0 / full_size;
    const vec2 uv_min = 0.5 * step_uv;
    const vec2 uv_max = tex_scale - 0.5 * step_uv;
    const vec2 c_uv = clamp(uv * tex_scale, uv_min, uv_max);
    vec3 out_rgb = SampleClamp(c_uv, uv_min, uv_max);
    if (region.fxaa > 0.0) {
      const vec2 h_step = 0.5 * step_uv;
      const vec3 nw = SampleClamp(c_uv + vec2(-h_step.x, -h_step.y), uv_min, uv_max);
      const vec3 ne = SampleClamp(c_uv + vec2( h_step.x, -h_step.y), uv_min, uv_max);
      const vec3 sw = SampleClamp(c_uv + vec2(-h_step.x,  h_step.y), uv_min, uv_max);
      const vec3 se = SampleClamp(c_uv + vec2( h_step.x,  h_step.y), uv_min, uv_max);
      const float lM  = Luma(out_rgb);
      const float lNW = Luma(nw);
      const float lNE = Luma(ne);
      const float lSW = Luma(sw);
      const float lSE = Luma(se);
      const float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
      const float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
      const float lRange = lMax - lMin;
      float edge_mask = 0.0;
      const float fxaa_w = clamp(region.fxaa, 0.0, 1.0);
      vec3 aa_rgb = out_rgb;
      if (lRange >= max(0.025, lMax * 0.10)) {
        vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
        const float dirReduce = max((lNW + lNE + lSW + lSE) * (0.25 * 0.125), 1.0 / 128.0);
        const float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
        dir = clamp(dir * rcpDirMin, vec2(-6.0), vec2(6.0)) * step_uv;
        const vec3 rgbA = 0.5 * (
            SampleClamp(c_uv + dir * (1.0 / 3.0 - 0.5), uv_min, uv_max) +
            SampleClamp(c_uv + dir * (2.0 / 3.0 - 0.5), uv_min, uv_max));
        const vec3 rgbB = rgbA * 0.5 + 0.25 * (
            SampleClamp(c_uv + dir * -0.5, uv_min, uv_max) +
            SampleClamp(c_uv + dir *  0.5, uv_min, uv_max));
        const float lB = Luma(rgbB);
        aa_rgb = (lB < lMin || lB > lMax) ? rgbA : rgbB;
        edge_mask = smoothstep(0.04, 0.20, lRange);
      }
      const float lAvg = 0.25 * (lNW + lNE + lSW + lSE);
      const float subpix = clamp(abs(lAvg - lM) / max(lRange, kEpsilon), 0.0, 1.0);
      const float sp_w = smoothstep(0.0, 1.0, subpix);
      const float subpix_blend = sp_w * sp_w * 0.45 * fxaa_w;
      const vec3 diag_avg = 0.25 * (nw + ne + sw + se);
      const vec3 aa_final = mix(aa_rgb, diag_avg, subpix_blend);
      out_rgb = mix(out_rgb, aa_final, fxaa_w);
      if (strength > 0.0) {
        const float eff_strength = strength * (1.0 - 0.85 * edge_mask * fxaa_w);
        const vec3 mn = min(out_rgb, min(min(nw, ne), min(sw, se)));
        const vec3 mx = max(out_rgb, max(max(nw, ne), max(sw, se)));
        const vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(kEpsilon)), 0.0, 1.0));
        const vec3 w = amp * (-0.125 * eff_strength);
        out_rgb = clamp((out_rgb + w * (nw + ne + sw + se)) / (vec3(1.0) + 4.0 * w), 0.0, 1.0);
      }
      if (region.clarity > 0.0) {
        const float l_hi = Luma(out_rgb) - Luma(diag_avg);
        out_rgb = clamp(out_rgb + vec3(l_hi * region.clarity * (1.0 - 0.85 * edge_mask)), 0.0, 1.0);
      }
    } else if (strength > 0.0) {
      const vec3 b = SampleClamp(c_uv + vec2(0.0, -step_uv.y), uv_min, uv_max);
      const vec3 d = SampleClamp(c_uv + vec2(-step_uv.x, 0.0), uv_min, uv_max);
      const vec3 f = SampleClamp(c_uv + vec2(step_uv.x, 0.0), uv_min, uv_max);
      const vec3 h = SampleClamp(c_uv + vec2(0.0, step_uv.y), uv_min, uv_max);
      const vec3 mn = min(out_rgb, min(min(b, d), min(f, h)));
      const vec3 mx = max(out_rgb, max(max(b, d), max(f, h)));
      const vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(kEpsilon)), 0.0, 1.0));
      const vec3 w = amp * (-0.125 * strength);
      out_rgb = clamp((out_rgb + w * (b + d + f + h)) / (vec3(1.0) + 4.0 * w), 0.0, 1.0);
    }
    color = vec4(ApplyShaderPack(out_rgb, p, size), 1.0);
    return;
  }
  if (strength <= 0.0) {
    const vec3 base = clamp(textureLod(upscaled, uv * vec2(size) / vec2(textureSize(upscaled, 0)), 0.0).rgb, 0.0, 1.0);
    color = vec4(ApplyShaderPack(base, p, size), 1.0);
    return;
  }

  const vec3 b = At(p + ivec2( 0, -1), size);
  const vec3 d = At(p + ivec2(-1,  0), size);
  const vec3 e = At(p, size);
  const vec3 f = At(p + ivec2( 1,  0), size);
  const vec3 h = At(p + ivec2( 0,  1), size);
  const vec3 mean = 0.25 * ((b + d) + (f + h));

  // Exact clipping headroom for the original RCAS cross kernel.
  const vec3 lower = e / max(4.0 * mean, vec3(kEpsilon));
  const vec3 upper = (1.0 - e) /
      max(4.0 * (1.0 - mean), vec3(kEpsilon));
  float w = clamp(Min3(min(lower, upper)), 0.0, kLobeLimit)
      * strength;

  const float bl = Luma(b);
  const float dl = Luma(d);
  const float el = Luma(e);
  const float fl = Luma(f);
  const float hl = Luma(h);
  const float lMin = min(el, min(min(bl, dl), min(fl, hl)));
  const float lMax = max(el, max(max(bl, dl), max(fl, hl)));
  const float lRange = lMax - lMin;

  // Original RCAS high-pass noise attenuation.
  const float residual = abs(el - 0.25 * ((bl + dl) + (fl + hl)));
  const float noise = clamp(residual / max(lRange, kEpsilon), 0.0, 1.0);
  w *= 1.0 - 0.5 * noise;

  const vec3 lo = min(e, min(min(b, d), min(f, h)));
  const vec3 hi = max(e, max(max(b, d), max(f, h)));
  const float rgbRange = Max3(hi - lo);

  // Low-contrast gate. Include RGB contrast so genuinely chromatic
  // detail does not disappear merely because its luma is constant.
  const float signal = max(lRange, 0.65 * rgbRange);
  w *= smoothstep(0.007, 0.035, signal);

  // Opposite-pair imbalance detects one-sided edge neighborhoods.
  const vec4 dif = abs(vec4(bl, dl, fl, hl) - el);
  const float total = (dif.x + dif.y) + (dif.z + dif.w);
  const float imbalance = (abs(dif.x - dif.w) +
      abs(dif.y - dif.z)) / max(total, kEpsilon);
  w *= 1.0 - 0.6 * imbalance * smoothstep(0.07, 0.35, lRange);

  // Positive high-pass gain equivalent to the negative RCAS lobe.
  const float fourW = 4.0 * w;
  const vec3 detail = (e - mean) * (fourW / (1.0 - fourW));

  // Mostly luminance sharpening, but recover chromatic structure
  // where RGB contrast is strong relative to luminance contrast.
  const float chromaMix = 0.65 * smoothstep(0.015, 0.09, rgbRange)
      * (1.0 - smoothstep(0.25, 0.85,
          lRange / max(rgbRange, kEpsilon)));
  const vec3 delta = mix(vec3(Luma(detail)), detail, chromaMix);

  // Bound the actual RGB correction after mixing, with one shared
  // scale instead of independently clipping active channels.
  const vec3 room = mix(e, 1.0 - e, greaterThan(delta, vec3(0.0)));
  const vec3 limit = mix(vec3(1.0), room / max(abs(delta), vec3(kEpsilon)),
      notEqual(delta, vec3(0.0)));
  const float scale = clamp(Min3(limit), 0.0, 1.0);
  color = vec4(ApplyShaderPack(clamp(e + scale * delta, 0.0, 1.0), p, size), 1.0);
}
