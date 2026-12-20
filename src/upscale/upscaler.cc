// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nightcap/upscale/upscaler.h"

#include <vk_mem_alloc.h>

#include <cstdio>
#include <utility>

#include "nightcap/upscale/fsr3.h"
#include "nightcap/upscale/sgsr2.h"
#include "nightcap/upscale/taa.h"
#include "shaders.inc"
#include "vulkan_parts.h"

namespace nightcap::upscale {

using graphics::VulkanFail;

namespace {

constexpr parts::Binding kDepthBindings[] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER}, {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}};

struct DepthPush {
    std::uint32_t render[2];
};

}  // namespace

Result<std::unique_ptr<Upscaler>> Upscaler::Create(UpscalerKind kind, const graphics::VulkanDevice& device,
                                                   std::mutex& queue_lock) {
    if (kind == UpscalerKind::kFsr3) {
        NIGHTCAP_TRY(made, Fsr3::Create(device, queue_lock));
        return std::unique_ptr<Upscaler>(std::move(made));
    }
    if (kind == UpscalerKind::kTaa) {
        NIGHTCAP_TRY(made, Taa::Create(device, queue_lock));
        return std::unique_ptr<Upscaler>(std::move(made));
    }
    NIGHTCAP_TRY(made, Sgsr2::Create(device, queue_lock));
    return std::unique_ptr<Upscaler>(std::move(made));
}

Result<void> Upscaler::Init(std::span<const VkDescriptorPoolSize> pool_sizes, std::uint32_t sets) {
    // The depth resolve's set joins the subclass's.
    std::vector<VkDescriptorPoolSize> sizes(pool_sizes.begin(), pool_sizes.end());
    sizes.push_back({VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1});
    sizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1});
    NIGHTCAP_TRY_VOID(InitHost(sizes, sets + 1, kSlotBytes));
    const VkDevice device = device_.device();
    NIGHTCAP_TRY(depth_layout, parts::SetLayout(device, kDepthBindings, VK_SHADER_STAGE_COMPUTE_BIT));
    depth_layout_ = depth_layout;
    NIGHTCAP_TRY(depth_pipeline_layout,
                 parts::PipelineLayout(device, depth_layout_, sizeof(DepthPush), VK_SHADER_STAGE_COMPUTE_BIT));
    depth_pipeline_layout_ = depth_pipeline_layout;
    NIGHTCAP_TRY(depth_single, parts::Compute(device, depth_pipeline_layout_, kDepthResolve));
    depth_single_ = depth_single;
    NIGHTCAP_TRY(depth_multisampled, parts::Compute(device, depth_pipeline_layout_, kDepthResolveMultisampled));
    depth_multisampled_ = depth_multisampled;
    NIGHTCAP_TRY(sharpener, Sharpener::Create(device_));
    sharpener_ = std::move(sharpener);
    return {};
}

Upscaler::~Upscaler() {
    const VkDevice device = device_.device();
    WaitIdle();
    for (Image* image : {&depth_[0], &depth_[1], &output_}) Destroy(*image);
    FreeRetired(true);
    sharpener_.reset();
    for (const VkPipeline pipeline : {depth_single_, depth_multisampled_}) {
        if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
    }
    if (depth_pipeline_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, depth_pipeline_layout_, nullptr);
    if (depth_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, depth_layout_, nullptr);
}

std::vector<Upscaler::Image*> Upscaler::AllImages() {
    std::vector<Image*> out{&depth_[0], &depth_[1], &output_};
    for (Image* image : Images()) out.push_back(image);
    return out;
}

Result<void> Upscaler::Resize(VkCommandBuffer commands, VkExtent2D render, VkExtent2D display) {
    // Buffers recorded earlier, submitted or not yet, may still read these.
    std::vector<Image> retired;
    for (Image* image : AllImages()) {
        if (image->image != VK_NULL_HANDLE) retired.push_back(std::exchange(*image, {}));
    }
    Retire(std::move(retired));
    ForgetBytes();
    render_ = {};
    display_ = {};
    valid_ = false;
    for (Image& depth : depth_) {
        NIGHTCAP_TRY(made, MakeImage(render, VK_FORMAT_R32_SFLOAT, kReadWrite));
        depth = made;
    }
    if (UsesOutput()) {
        NIGHTCAP_TRY(output, MakeImage(display, VK_FORMAT_R16G16B16A16_SFLOAT, kReadWrite));
        output_ = output;
    }
    NIGHTCAP_TRY_VOID(MakeImages(render, display));
    std::vector<VkImage> images;
    for (Image* image : AllImages()) {
        if (image->image != VK_NULL_HANDLE) images.push_back(image->image);
    }
    parts::ToGeneral(commands, images);
    Prepare(commands);
    parts::Barrier(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    render_ = render;
    display_ = display;
    std::fprintf(stderr, "[upscale] %s %ux%u -> %ux%u, %.1f MiB of images\n", name(), render.width, render.height,
                 display.width, display.height, static_cast<double>(bytes()) / (1024.0 * 1024.0));
    return {};
}

Result<void> Upscaler::Record(VkCommandBuffer commands, const SceneInputs& inputs) {
    if (inputs.render.width == 0 || inputs.render.height == 0 || inputs.display.width == 0 ||
        inputs.display.height == 0) {
        return fail(std::string(name()) + " needs a scene and a display size");
    }
    if (inputs.render.width != render_.width || inputs.render.height != render_.height ||
        inputs.display.width != display_.width || inputs.display.height != display_.height) {
        NIGHTCAP_TRY_VOID(Resize(commands, inputs.render, inputs.display));
    }
    FreeRetired(false);
    const Slot slot = NextSlot();
    Frame frame;
    frame.slot = slot.index;
    frame.pool = slot.pool;
    frame.offset = slot.offset;
    frame.mapped = slot.mapped;
    frame.depth = depth_[depth_at_].view;
    frame.previous_depth = depth_[depth_at_ ^ 1].view;
    frame.reset = inputs.camera.reset || !valid_;

    // The previous frame's draw read the output and history this frame writes.
    parts::Barrier(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    if (!ConvertsDepth(inputs)) {
        NIGHTCAP_TRY(depth_set, Allocate(frame.pool, depth_layout_));
        parts::Writes writes;
        writes.Sampled(depth_set, 0, nearest(), inputs.depth, inputs.depth_layout).Storage(depth_set, 1, frame.depth);
        writes.Send(device_.device());
        if (inputs.step) inputs.step("depth");
        const DepthPush push{{render_.width, render_.height}};
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE,
                          inputs.depth_samples > 1 ? depth_multisampled_ : depth_single_);
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, depth_pipeline_layout_, 0, 1, &depth_set, 0,
                                nullptr);
        vkCmdPushConstants(commands, depth_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vkCmdDispatch(commands, parts::Groups(render_.width), parts::Groups(render_.height), 1);
        parts::Barrier(commands, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    }

    NIGHTCAP_TRY_VOID(RecordPasses(commands, inputs, frame));
    parts::Barrier(commands, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
    depth_at_ ^= 1;
    valid_ = true;
    return {};
}

Result<void> Upscaler::Draw(VkCommandBuffer commands, const DrawTarget& target, const VkViewport& viewport,
                            const VkRect2D& scissor) {
    if (!valid_) return fail(std::string(name()) + " has nothing to draw yet");
    return sharpener_->Draw(commands, Shown(), VK_IMAGE_LAYOUT_GENERAL, display_, target, viewport, scissor,
                            depth_[depth_at_ ^ 1].view, VK_IMAGE_LAYOUT_GENERAL);
}

}  // namespace nightcap::upscale
