// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_UPSCALE_SHARPEN_H_
#define NIGHTCAP_UPSCALE_SHARPEN_H_

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "nightcap/base/result.h"
#include "nightcap/graphics/vulkan_device.h"

namespace nightcap::upscale {

struct DrawTarget {
    std::array<VkFormat, 8> colors{};
    std::uint32_t color_count = 0;
    VkFormat depth = VK_FORMAT_UNDEFINED;
    VkFormat stencil = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    // SA-RCAS strength, 0 to 1; 0 draws the picture as it is.
    float sharpness = 0.0F;

    friend bool operator==(const DrawTarget&, const DrawTarget&) = default;
};

// Used by the upscalers, and alone when no upscaler runs.
class Sharpener {
public:
    static Result<std::unique_ptr<Sharpener>> Create(const graphics::VulkanDevice& device);
    ~Sharpener();
    Sharpener(const Sharpener&) = delete;
    Sharpener& operator=(const Sharpener&) = delete;

    // Inside rendering: the `used` top-left corner of `picture`, sharpened, over
    // `viewport` (a Metal viewport, top-left origin). The picture must be in
    // `layout` and readable by fragment shaders; the caller re-sends its own
    // state after.
    Result<void> Draw(VkCommandBuffer commands, VkImageView picture, VkImageLayout layout, VkExtent2D used,
                      const DrawTarget& target, const VkViewport& viewport, const VkRect2D& scissor,
                      VkImageView depth = VK_NULL_HANDLE, VkImageLayout depth_layout = VK_IMAGE_LAYOUT_UNDEFINED,
                      bool spatial_upscale = false);

private:
    struct Pipeline {
        DrawTarget target;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };
    // More than the frames the queue can have in flight, so a set is never
    // rewritten while the GPU reads it.
    static constexpr std::size_t kSlots = 8;

    explicit Sharpener(const graphics::VulkanDevice& device) : device_(device) {}
    Result<void> Init();
    Result<VkPipeline> PipelineFor(const DrawTarget& target);

    const graphics::VulkanDevice& device_;
    VkSampler linear_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkShaderModule vertex_ = VK_NULL_HANDLE;
    VkShaderModule fragment_ = VK_NULL_HANDLE;
    std::vector<Pipeline> pipelines_;
    std::array<VkDescriptorPool, kSlots> pools_{};
    std::uint64_t draws_ = 0;
};

}

#endif
