#!/usr/bin/env bash
# Nightcap Mac Mod — Portable Launcher with Intel HD 530 / Low-End iGPU Preset
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Override any flag on the command line, e.g.:
#   NIGHTCAP_MOD_FG_MODE=spacewarp ./tools/nightcap-mod.sh
#   NIGHTCAP_MOD_PRESET=anime ./tools/nightcap-mod.sh
#   NIGHTCAP_MOD_FRAMEGEN=0 ./tools/nightcap-mod.sh
#   NIGHTCAP_GPU_REPORT=10 ./tools/nightcap-mod.sh
#   NIGHTCAP_BIN=/path/to/nightcap ./tools/nightcap-mod.sh

set -euo pipefail

# Sampler AF / Mip LOD bias, Combat DRS (40-80%), AO off, Half-Rate 50% Shadows, UMA zero-copy
export NIGHTCAP_MOD_ANISO="${NIGHTCAP_MOD_ANISO:-4}"
export NIGHTCAP_MOD_MIP_BIAS="${NIGHTCAP_MOD_MIP_BIAS:-auto}"
export NIGHTCAP_MOD_AO="${NIGHTCAP_MOD_AO:-off}"
export NIGHTCAP_MOD_SHADOW_SCALE="${NIGHTCAP_MOD_SHADOW_SCALE:-50}"
export NIGHTCAP_MOD_SHADOW_RATE="${NIGHTCAP_MOD_SHADOW_RATE:-2}"
export NIGHTCAP_MOD_UMA="${NIGHTCAP_MOD_UMA:-auto}"
export NIGHTCAP_MOD_DRS="${NIGHTCAP_MOD_DRS:-1}"
export NIGHTCAP_MOD_DRS_MIN="${NIGHTCAP_MOD_DRS_MIN:-40}"
export NIGHTCAP_MOD_DRS_MAX="${NIGHTCAP_MOD_DRS_MAX:-80}"

# Persistent caches, safe shader skip, SGSR 2 Lite, Vulkan-safe fast-math
export NIGHTCAP_MOD_PIPELINE_CACHE="${NIGHTCAP_MOD_PIPELINE_CACHE:-1}"
export NIGHTCAP_MOD_SPIRV_CACHE="${NIGHTCAP_MOD_SPIRV_CACHE:-1}"
export NIGHTCAP_MOD_SKIP="${NIGHTCAP_MOD_SKIP:-clouds}"
export NIGHTCAP_MOD_SGSR2_FAST="${NIGHTCAP_MOD_SGSR2_FAST:-1}"
export NIGHTCAP_MOD_FASTMATH="${NIGHTCAP_MOD_FASTMATH:-1}"

# Fast 1-Pass spatial upscaler + hd530 zero-extra-pass shader pack (Clarity + ACES + Vibrance)
export NIGHTCAP_MOD_FAST_UPSCALE="${NIGHTCAP_MOD_FAST_UPSCALE:-1}"
export NIGHTCAP_MOD_RESHADE="${NIGHTCAP_MOD_RESHADE:-1}"
export NIGHTCAP_MOD_PRESET="${NIGHTCAP_MOD_PRESET:-hd530}"

# Edge-Directed FXAA Lite + Nightcap-FG v3 (clean 2x real-depth interpolation)
export NIGHTCAP_MOD_FXAA="${NIGHTCAP_MOD_FXAA:-1}"
export NIGHTCAP_MOD_FRAMEGEN="${NIGHTCAP_MOD_FRAMEGEN:-1}"
export NIGHTCAP_MOD_FG_MODE="${NIGHTCAP_MOD_FG_MODE:-dlss}"

if [[ -n "${NIGHTCAP_BIN:-}" ]]; then
  bin="$NIGHTCAP_BIN"
elif [[ -x "$HOME/.local/opt/nightcap-mac-mod/bin/nightcap" ]]; then
  bin="$HOME/.local/opt/nightcap-mac-mod/bin/nightcap"
elif command -v nightcap >/dev/null 2>&1; then
  bin="$(command -v nightcap)"
else
  printf 'error: nightcap binary not found. Build it first or set NIGHTCAP_BIN=/path/to/nightcap\n' >&2
  exit 1
fi

exec "$bin" "$@"
