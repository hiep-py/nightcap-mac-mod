// Copyright 2026 nightcap-mac-mod
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_UPSCALE_FRAMEGEN_H_
#define NIGHTCAP_UPSCALE_FRAMEGEN_H_

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "nightcap/base/result.h"
#include "nightcap/graphics/vulkan_device.h"
#include "nightcap/graphics/vulkan_swapchain.h"

struct VmaAllocation_T;

namespace nightcap::upscale {

struct FrameGenCamera {
    std::array<float, 16> clip_to_previous{};
    bool reset = true;
    bool valid = false;
    VkImageView pure3d_view = VK_NULL_HANDLE;
    VkExtent2D pure3d_extent{};
    VkImageView depth_view = VK_NULL_HANDLE;
    VkExtent2D depth_extent{};
    std::shared_ptr<const void> pure3d_keep;
    std::shared_ptr<const void> depth_keep;
};

struct FrameGenOutput {
    VkSemaphore real_ready = VK_NULL_HANDLE;
    VkSemaphore fg_ready = VK_NULL_HANDLE;
    VkSemaphore timeline = VK_NULL_HANDLE;
    std::uint64_t timeline_value = 0;
    std::weak_ptr<const void> timeline_owner;
    bool generated = false;
};

// Downsamples Roblox's reverse-Z depth buffer (single- or multi-sampled) into
// a 1/4-display-res conventional device-depth R32F texture for Nightcap-FG v2.
class FgDepthResolver final {
public:
    static Result<std::unique_ptr<FgDepthResolver>> Create(const graphics::VulkanDevice& device);
    ~FgDepthResolver();

    FgDepthResolver(const FgDepthResolver&) = delete;
    FgDepthResolver& operator=(const FgDepthResolver&) = delete;

    Result<void> Record(VkCommandBuffer cmd, VkImageView src_depth, VkImageLayout src_layout, std::uint32_t samples,
                        VkExtent2D render, VkImageView dst_depth, VkExtent2D dst_size);

private:
    static constexpr std::size_t kSlots = 8;

    explicit FgDepthResolver(const graphics::VulkanDevice& device) : device_(device) {}
    Result<void> Init();

    const graphics::VulkanDevice& device_;
    VkSampler nearest_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline single_pipeline_ = VK_NULL_HANDLE;
    VkPipeline ms_pipeline_ = VK_NULL_HANDLE;
    std::array<VkDescriptorPool, kSlots> pools_{};
    std::uint64_t draws_ = 0;
};

// Nightcap-FG v2 ("Breakthrough Edition"):
// - Split-Layer Pure-3D + 100% pixel-perfect UI compositing
// - Real 3D Depth-seeded optical flow + Depth-guided disocclusion inpainting
// - 5-tap Catmull-Rom Sharp Warp
// - Supports 2x ("dlss"), Adaptive 3x ("3x"), and zero-latency SpaceWarp ("spacewarp")
class FrameGen final {
public:
    static Result<std::unique_ptr<FrameGen>> Create(const graphics::VulkanDevice& device);
    ~FrameGen();

    FrameGen(const FrameGen&) = delete;
    FrameGen& operator=(const FrameGen&) = delete;

    // Caller must hold the Vulkan queue lock. `real_frame` must already be in
    // VK_IMAGE_LAYOUT_PRESENT_SRC_KHR and is left in PRESENT_SRC_KHR.
    // `fg_frame`, when present, must only be supplied when has_prev() && !scene_cut.
    Result<FrameGenOutput> Process(const graphics::VulkanSwapchain::Frame& real_frame,
                                   std::optional<graphics::VulkanSwapchain::Frame> fg_frame,
                                   const FrameGenCamera& camera, bool scene_cut, float alpha = 0.5F,
                                   bool compute_flow = false);

    // Runs only Pass 4 (fg_warp.frag) reusing the latest history & motion field.
    // Used for the 2nd intermediate frame in 3x mode and midpoint SpaceWarp.
    Result<FrameGenOutput> SynthesizeExtra(const graphics::VulkanSwapchain::Frame& fg_frame, float alpha,
                                           bool extrapolate, std::array<float, 2> mouse_mv);

    void Reset();
    bool has_prev() const { return has_prev_; }
    double last_gpu_ms() const { return last_gpu_ms_; }

private:
    struct Image {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VmaAllocation_T* memory = nullptr;
    };

    struct Slot {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore real_done = VK_NULL_HANDLE;
        VkSemaphore fg_done = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkQueryPool timing = VK_NULL_HANDLE;
        bool timing_pending = false;
    };

    struct Timeline {
        VkDevice device = VK_NULL_HANDLE;
        VkSemaphore semaphore = VK_NULL_HANDLE;
        std::uint64_t value = 0;
        ~Timeline();
    };

    static constexpr std::size_t kSlots = 3;

    explicit FrameGen(const graphics::VulkanDevice& device) : device_(device) {}
    Result<void> Init();
    Result<void> EnsureTargets(VkExtent2D extent, VkFormat format);
    Result<void> EnsureWarpPipeline(VkFormat format);
    Result<Image> MakeImage(VkExtent2D extent, VkFormat format, VkImageUsageFlags usage);
    void DestroyImage(Image& img);
    void DestroyTargets();
    void ClearSceneSnapshots();

    const graphics::VulkanDevice& device_;
    float timestamp_period_ = 0.0F;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkSampler linear_ = VK_NULL_HANDLE;

    VkShaderModule vert_module_ = VK_NULL_HANDLE;
    VkShaderModule warp_module_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout luma_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout luma_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline luma_pipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout flow_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout flow_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline flow_pipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout smooth_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout smooth_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline smooth_pipeline_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout warp_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout warp_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline warp_pipeline_ = VK_NULL_HANDLE;
    VkFormat warp_format_ = VK_FORMAT_UNDEFINED;

    VkExtent2D extent_{};
    VkExtent2D luma_extent_{};
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    std::array<Image, 2> hist_{};
    std::array<Image, 2> luma_{};
    Image mv_raw_{};
    Image mv_smooth_{};
    bool aux_in_general_ = false;
    bool has_prev_ = false;
    std::size_t curr_slot_ = 0;

    std::array<VkImageView, 2> pure3d_views_{};
    std::array<VkImageView, 2> depth_views_{};
    std::array<std::shared_ptr<const void>, 2> pure3d_keeps_{};
    std::array<std::shared_ptr<const void>, 2> depth_keeps_{};
    std::array<bool, 2> has_pure3d_{};
    std::array<bool, 2> has_depth_{};

    std::array<Slot, kSlots> slots_{};
    std::uint64_t submit_index_ = 0;
    std::shared_ptr<Timeline> timeline_;
    double last_gpu_ms_ = 0.0;
};

}  // namespace nightcap::upscale

#endif
