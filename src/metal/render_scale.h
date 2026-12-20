// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_SRC_METAL_RENDER_SCALE_H_
#define NIGHTCAP_SRC_METAL_RENDER_SCALE_H_

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>

#include "nightcap/metal/command.h"
#include "nightcap/metal/resources.h"

namespace nightcap::metal {

// What a render target is when the 3D world is drawn below full size.
enum class TargetFit {
    kKeep,
    // The screen's size or a power-of-two division of it: made at `size`.
    kScaled,
    // Readable by the CPU (shared or managed): scaling it would break getBytes.
    kReadable,
    // Written by shaders a thread a pixel, over the size the client asked for.
    kWritten,
};

struct ScaledTarget {
    TargetFit fit = TargetFit::kKeep;
    VkExtent2D size{};
};

// `percent` below 100 scales private 2D render targets whose size is the
// screen's halved 0 to 5 times, rounded either way; the bloom chain halves
// down to 1/32.
ScaledTarget FitTarget(const TextureDescriptor& descriptor, VkExtent2D screen, int percent);

std::optional<VkExtent2D> ScaledTargetSize(const TextureDescriptor& descriptor);

// Current scene render scale percentage (1..100).
int SceneRenderScale();

// `region` in the client's units, as texels of the image `texture` made:
// outward, clamped to the level.
TextureRegion MadeRegion(const Texture& texture, TextureRegion region);

}

#endif
