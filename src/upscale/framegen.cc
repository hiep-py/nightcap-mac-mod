// Copyright 2026 nightcap-mac-mod
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nightcap/upscale/framegen.h"

#include <vk_mem_alloc.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "shaders.inc"
#include "vulkan_parts.h"

namespace nightcap::upscale {

using graphics::VulkanFail;

namespace {

constexpr std::uint64_t kFenceTimeoutNs = 1'000'000'000ULL;

constexpr parts::Binding kDepthDownBindings[] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}};

constexpr parts::Binding kLumaBindings[] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}};

constexpr parts::Binding kFlowBindings[] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER}};

constexpr parts::Binding kSmoothBindings[] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER}};

constexpr parts::Binding kWarpBindings[] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER}};

struct DepthDownPush {
    std::uint32_t render_w;
    std::uint32_t render_h;
    std::uint32_t dst_w;
    std::uint32_t dst_h;
};
static_assert(sizeof(DepthDownPush) == 16);

struct LumaPush {
    std::uint32_t width;
    std::uint32_t height;
};
static_assert(sizeof(LumaPush) == 8);

struct SmoothPush {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t has_depth;
};
static_assert(sizeof(SmoothPush) == 12);

struct FlowPush {
    std::array<float, 16> clip_to_previous;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t has_camera;
    std::uint32_t reset;
    float max_mv;
    std::uint32_t has_depth;
};
static_assert(sizeof(FlowPush) == 88);

struct WarpPush {
    float alpha;
    float scene_cut;
    float ui_thresh;
    float disocc_thresh;
    float has_pure3d;
    float has_depth;
    float extrapolate;
    float sharp_warp;
    float mouse_mv_x;
    float mouse_mv_y;
    float inv_w;
    float inv_h;
};
static_assert(sizeof(WarpPush) == 48);

void ImageBarrier(VkCommandBuffer commands, VkImage image, VkImageLayout from, VkImageLayout to,
                  VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                  VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dep);
}

Result<VkDescriptorSet> AllocSet(VkDevice device, VkDescriptorPool pool, VkDescriptorSetLayout layout) {
    VkDescriptorSetAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc.descriptorPool = pool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (const VkResult result = vkAllocateDescriptorSets(device, &alloc, &set); result != VK_SUCCESS) {
        return VulkanFail("vkAllocateDescriptorSets", result);
    }
    return set;
}

bool SharpWarpEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NIGHTCAP_MOD_FG_SHARP");
        if (v == nullptr || v[0] == '\0') return false;
        const std::string_view sv(v);
        return sv == "1" || sv == "true" || sv == "on" || sv == "yes";
    }();
    return enabled;
}

}  // namespace

// --- FgDepthResolver ---

Result<std::unique_ptr<FgDepthResolver>> FgDepthResolver::Create(const graphics::VulkanDevice& device) {
    std::unique_ptr<FgDepthResolver> made(new FgDepthResolver(device));
    NIGHTCAP_TRY_VOID(made->Init());
    return made;
}

Result<void> FgDepthResolver::Init() {
    const VkDevice device = device_.device();
    NIGHTCAP_TRY(nearest, parts::Sampler(device, VK_FILTER_NEAREST));
    nearest_ = nearest;
    NIGHTCAP_TRY(set_layout, parts::SetLayout(device, kDepthDownBindings, VK_SHADER_STAGE_COMPUTE_BIT));
    set_layout_ = set_layout;
    NIGHTCAP_TRY(pl, parts::PipelineLayout(device, set_layout_, sizeof(DepthDownPush), VK_SHADER_STAGE_COMPUTE_BIT));
    pipe_layout_ = pl;
    NIGHTCAP_TRY(single, parts::Compute(device, pipe_layout_, kFgDepthDown));
    single_pipeline_ = single;
    NIGHTCAP_TRY(ms, parts::Compute(device, pipe_layout_, kFgDepthDownMs));
    ms_pipeline_ = ms;

    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
    VkDescriptorPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.maxSets = 1;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    for (VkDescriptorPool& p : pools_) {
        if (const VkResult r = vkCreateDescriptorPool(device, &pool, nullptr, &p); r != VK_SUCCESS) {
            return VulkanFail("vkCreateDescriptorPool(fg_depth)", r);
        }
    }
    return {};
}

FgDepthResolver::~FgDepthResolver() {
    const VkDevice device = device_.device();
    for (const VkDescriptorPool p : pools_) {
        if (p != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, p, nullptr);
    }
    for (const VkPipeline p : {single_pipeline_, ms_pipeline_}) {
        if (p != VK_NULL_HANDLE) vkDestroyPipeline(device, p, nullptr);
    }
    if (pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipe_layout_, nullptr);
    if (set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
    if (nearest_ != VK_NULL_HANDLE) vkDestroySampler(device, nearest_, nullptr);
}

Result<void> FgDepthResolver::Record(VkCommandBuffer cmd, VkImageView src_depth, VkImageLayout src_layout,
                                     std::uint32_t samples, VkExtent2D render, VkImageView dst_depth,
                                     VkExtent2D dst_size) {
    if (render.width == 0 || render.height == 0 || dst_size.width == 0 || dst_size.height == 0) return {};
    const VkDevice device = device_.device();
    const VkDescriptorPool pool = pools_[draws_++ % kSlots];
    vkResetDescriptorPool(device, pool, 0);
    NIGHTCAP_TRY(set, AllocSet(device, pool, set_layout_));
    parts::Writes writes;
    writes.Sampled(set, 0, nearest_, src_depth, src_layout);
    writes.Storage(set, 1, dst_depth);
    writes.Send(device);

    const DepthDownPush pc{render.width, render.height, dst_size.width, dst_size.height};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, samples > 1 ? ms_pipeline_ : single_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, parts::Groups(dst_size.width), parts::Groups(dst_size.height), 1);
    return {};
}

// --- FrameGen ---

FrameGen::Timeline::~Timeline() {
    if (device == VK_NULL_HANDLE || semaphore == VK_NULL_HANDLE) return;
    if (value > 0) {
        VkSemaphoreWaitInfo wait{};
        wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wait.semaphoreCount = 1;
        wait.pSemaphores = &semaphore;
        wait.pValues = &value;
        vkWaitSemaphores(device, &wait, kFenceTimeoutNs);
    }
    vkDestroySemaphore(device, semaphore, nullptr);
}

Result<std::unique_ptr<FrameGen>> FrameGen::Create(const graphics::VulkanDevice& device) {
    std::unique_ptr<FrameGen> made(new FrameGen(device));
    NIGHTCAP_TRY_VOID(made->Init());
    return made;
}

Result<void> FrameGen::Init() {
    const VkDevice device = device_.device();
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(device_.physical_device(), &props);
    timestamp_period_ = props.limits.timestampPeriod;

    NIGHTCAP_TRY(linear, parts::Sampler(device, VK_FILTER_LINEAR));
    linear_ = linear;

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = device_.queue_family();
    if (const VkResult result = vkCreateCommandPool(device, &pool_info, nullptr, &command_pool_);
        result != VK_SUCCESS) {
        return VulkanFail("vkCreateCommandPool", result);
    }

    NIGHTCAP_TRY(luma_set, parts::SetLayout(device, kLumaBindings, VK_SHADER_STAGE_COMPUTE_BIT));
    luma_set_layout_ = luma_set;
    NIGHTCAP_TRY(luma_pl,
                 parts::PipelineLayout(device, luma_set_layout_, sizeof(LumaPush), VK_SHADER_STAGE_COMPUTE_BIT));
    luma_pipe_layout_ = luma_pl;
    NIGHTCAP_TRY(luma_p, parts::Compute(device, luma_pipe_layout_, kFgLuma));
    luma_pipeline_ = luma_p;

    NIGHTCAP_TRY(flow_set, parts::SetLayout(device, kFlowBindings, VK_SHADER_STAGE_COMPUTE_BIT));
    flow_set_layout_ = flow_set;
    NIGHTCAP_TRY(flow_pl,
                 parts::PipelineLayout(device, flow_set_layout_, sizeof(FlowPush), VK_SHADER_STAGE_COMPUTE_BIT));
    flow_pipe_layout_ = flow_pl;
    NIGHTCAP_TRY(flow_p, parts::Compute(device, flow_pipe_layout_, kFgFlow));
    flow_pipeline_ = flow_p;

    NIGHTCAP_TRY(smooth_set, parts::SetLayout(device, kSmoothBindings, VK_SHADER_STAGE_COMPUTE_BIT));
    smooth_set_layout_ = smooth_set;
    NIGHTCAP_TRY(smooth_pl,
                 parts::PipelineLayout(device, smooth_set_layout_, sizeof(SmoothPush), VK_SHADER_STAGE_COMPUTE_BIT));
    smooth_pipe_layout_ = smooth_pl;
    NIGHTCAP_TRY(smooth_p, parts::Compute(device, smooth_pipe_layout_, kFgSmooth));
    smooth_pipeline_ = smooth_p;

    NIGHTCAP_TRY(warp_set, parts::SetLayout(device, kWarpBindings, VK_SHADER_STAGE_FRAGMENT_BIT));
    warp_set_layout_ = warp_set;
    NIGHTCAP_TRY(warp_pl,
                 parts::PipelineLayout(device, warp_set_layout_, sizeof(WarpPush), VK_SHADER_STAGE_FRAGMENT_BIT));
    warp_pipe_layout_ = warp_pl;
    NIGHTCAP_TRY(vert, parts::Module(device, kSaRcasVertex));
    vert_module_ = vert;
    NIGHTCAP_TRY(warp_frag, parts::Module(device, kFgWarpFragment));
    warp_module_ = warp_frag;

    auto tl = std::make_shared<Timeline>();
    tl->device = device;
    VkSemaphoreTypeCreateInfo tl_type{};
    tl_type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tl_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tl_type.initialValue = 0;
    VkSemaphoreCreateInfo tl_info{};
    tl_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    tl_info.pNext = &tl_type;
    if (const VkResult result = vkCreateSemaphore(device, &tl_info, nullptr, &tl->semaphore); result != VK_SUCCESS) {
        return VulkanFail("vkCreateSemaphore(timeline)", result);
    }
    timeline_ = std::move(tl);

    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4}};
    VkDescriptorPoolCreateInfo desc_pool{};
    desc_pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    desc_pool.maxSets = 4;
    desc_pool.poolSizeCount = 2;
    desc_pool.pPoolSizes = pool_sizes;

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkSemaphoreCreateInfo sem_info{};
    sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkQueryPoolCreateInfo query_info{};
    query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_info.queryCount = 2;

    for (Slot& slot : slots_) {
        VkCommandBufferAllocateInfo cb_info{};
        cb_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cb_info.commandPool = command_pool_;
        cb_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_info.commandBufferCount = 1;
        if (const VkResult r = vkAllocateCommandBuffers(device, &cb_info, &slot.commands); r != VK_SUCCESS) {
            return VulkanFail("vkAllocateCommandBuffers", r);
        }
        if (const VkResult r = vkCreateFence(device, &fence_info, nullptr, &slot.fence); r != VK_SUCCESS) {
            return VulkanFail("vkCreateFence", r);
        }
        if (const VkResult r = vkCreateSemaphore(device, &sem_info, nullptr, &slot.real_done); r != VK_SUCCESS) {
            return VulkanFail("vkCreateSemaphore", r);
        }
        if (const VkResult r = vkCreateSemaphore(device, &sem_info, nullptr, &slot.fg_done); r != VK_SUCCESS) {
            return VulkanFail("vkCreateSemaphore", r);
        }
        if (const VkResult r = vkCreateDescriptorPool(device, &desc_pool, nullptr, &slot.pool); r != VK_SUCCESS) {
            return VulkanFail("vkCreateDescriptorPool", r);
        }
        if (const VkResult r = vkCreateQueryPool(device, &query_info, nullptr, &slot.timing); r != VK_SUCCESS) {
            return VulkanFail("vkCreateQueryPool", r);
        }
    }

    std::fprintf(stderr,
                 "[nightcap-mod] Nightcap-FG v2 initialized (Split-Layer 3D + Real Depth + Catmull-Rom + SpaceWarp)\n");
    return {};
}

FrameGen::~FrameGen() {
    const VkDevice device = device_.device();
    vkQueueWaitIdle(device_.queue());
    for (Slot& slot : slots_) {
        if (slot.fence != VK_NULL_HANDLE) {
            vkWaitForFences(device, 1, &slot.fence, VK_TRUE, kFenceTimeoutNs);
            vkDestroyFence(device, slot.fence, nullptr);
        }
        if (slot.real_done != VK_NULL_HANDLE) vkDestroySemaphore(device, slot.real_done, nullptr);
        if (slot.fg_done != VK_NULL_HANDLE) vkDestroySemaphore(device, slot.fg_done, nullptr);
        if (slot.pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, slot.pool, nullptr);
        if (slot.timing != VK_NULL_HANDLE) vkDestroyQueryPool(device, slot.timing, nullptr);
    }
    ClearSceneSnapshots();
    DestroyTargets();
    if (warp_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device, warp_pipeline_, nullptr);
    if (warp_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, warp_pipe_layout_, nullptr);
    if (warp_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, warp_set_layout_, nullptr);
    if (smooth_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device, smooth_pipeline_, nullptr);
    if (smooth_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, smooth_pipe_layout_, nullptr);
    if (smooth_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, smooth_set_layout_, nullptr);
    if (flow_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device, flow_pipeline_, nullptr);
    if (flow_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, flow_pipe_layout_, nullptr);
    if (flow_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, flow_set_layout_, nullptr);
    if (luma_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device, luma_pipeline_, nullptr);
    if (luma_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, luma_pipe_layout_, nullptr);
    if (luma_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, luma_set_layout_, nullptr);
    for (const VkShaderModule m : {vert_module_, warp_module_}) {
        if (m != VK_NULL_HANDLE) vkDestroyShaderModule(device, m, nullptr);
    }
    if (command_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device, command_pool_, nullptr);
    if (linear_ != VK_NULL_HANDLE) vkDestroySampler(device, linear_, nullptr);
    timeline_.reset();
}

void FrameGen::ClearSceneSnapshots() {
    pure3d_views_.fill(VK_NULL_HANDLE);
    depth_views_.fill(VK_NULL_HANDLE);
    pure3d_keeps_.fill({});
    depth_keeps_.fill({});
    has_pure3d_.fill(false);
    has_depth_.fill(false);
}

void FrameGen::Reset() {
    has_prev_ = false;
    curr_slot_ = 0;
    ClearSceneSnapshots();
}

void FrameGen::DestroyImage(Image& img) {
    if (img.view != VK_NULL_HANDLE) vkDestroyImageView(device_.device(), img.view, nullptr);
    if (img.image != VK_NULL_HANDLE) vmaDestroyImage(device_.allocator(), img.image, img.memory);
    img = {};
}

void FrameGen::DestroyTargets() {
    ClearSceneSnapshots();
    for (Image& h : hist_) DestroyImage(h);
    for (Image& l : luma_) DestroyImage(l);
    DestroyImage(mv_raw_);
    DestroyImage(mv_smooth_);
    extent_ = {};
    luma_extent_ = {};
    format_ = VK_FORMAT_UNDEFINED;
    aux_in_general_ = false;
    has_prev_ = false;
}

Result<FrameGen::Image> FrameGen::MakeImage(VkExtent2D extent, VkFormat format, VkImageUsageFlags usage) {
    Image out;
    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {extent.width, extent.height, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo alloc{};
    alloc.usage = VMA_MEMORY_USAGE_AUTO;
    if (const VkResult r =
            vmaCreateImage(device_.allocator(), &info, &alloc, &out.image, &out.memory, nullptr);
        r != VK_SUCCESS) {
        return VulkanFail("vmaCreateImage(framegen)", r);
    }
    VkImageViewCreateInfo view{};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = out.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (const VkResult r = vkCreateImageView(device_.device(), &view, nullptr, &out.view); r != VK_SUCCESS) {
        DestroyImage(out);
        return VulkanFail("vkCreateImageView(framegen)", r);
    }
    return out;
}

Result<void> FrameGen::EnsureTargets(VkExtent2D extent, VkFormat format) {
    if (extent_.width == extent.width && extent_.height == extent.height && format_ == format &&
        hist_[0].image != VK_NULL_HANDLE) {
        return {};
    }
    vkQueueWaitIdle(device_.queue());
    DestroyTargets();
    const VkExtent2D luma_ext{std::max(1U, (extent.width + 7U) / 8U), std::max(1U, (extent.height + 7U) / 8U)};
    const VkImageUsageFlags hist_usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags aux_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    for (std::size_t i = 0; i < 2; ++i) {
        NIGHTCAP_TRY(h, MakeImage(extent, format, hist_usage));
        hist_[i] = h;
        NIGHTCAP_TRY(l, MakeImage(luma_ext, VK_FORMAT_R16_SFLOAT, aux_usage));
        luma_[i] = l;
    }
    NIGHTCAP_TRY(mr, MakeImage(luma_ext, VK_FORMAT_R16G16B16A16_SFLOAT, aux_usage));
    mv_raw_ = mr;
    NIGHTCAP_TRY(ms, MakeImage(luma_ext, VK_FORMAT_R16G16B16A16_SFLOAT, aux_usage));
    mv_smooth_ = ms;
    extent_ = extent;
    luma_extent_ = luma_ext;
    format_ = format;
    aux_in_general_ = false;
    has_prev_ = false;
    curr_slot_ = 0;
    std::fprintf(stderr, "[nightcap-mod] Nightcap-FG targets %ux%u (flow %ux%u)\n", extent.width, extent.height,
                 luma_ext.width, luma_ext.height);
    return {};
}

Result<void> FrameGen::EnsureWarpPipeline(VkFormat format) {
    if (warp_pipeline_ != VK_NULL_HANDLE && warp_format_ == format) return {};
    if (warp_pipeline_ != VK_NULL_HANDLE) {
        vkQueueWaitIdle(device_.queue());
        vkDestroyPipeline(device_.device(), warp_pipeline_, nullptr);
        warp_pipeline_ = VK_NULL_HANDLE;
    }
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert_module_;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = warp_module_;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState ba{};
    ba.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &ba;
    const VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo rend{};
    rend.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend.colorAttachmentCount = 1;
    rend.pColorAttachmentFormats = &format;

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rend;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vi;
    info.pInputAssemblyState = &ia;
    info.pViewportState = &vp;
    info.pRasterizationState = &rs;
    info.pMultisampleState = &ms;
    info.pColorBlendState = &cb;
    info.pDynamicState = &ds;
    info.layout = warp_pipe_layout_;

    VkPipeline created = VK_NULL_HANDLE;
    if (const VkResult r = vkCreateGraphicsPipelines(device_.device(), VK_NULL_HANDLE, 1, &info, nullptr, &created);
        r != VK_SUCCESS) {
        return VulkanFail("vkCreateGraphicsPipelines(framegen)", r);
    }
    warp_pipeline_ = created;
    warp_format_ = format;
    return {};
}

Result<FrameGenOutput> FrameGen::Process(const graphics::VulkanSwapchain::Frame& real_frame,
                                         std::optional<graphics::VulkanSwapchain::Frame> fg_frame,
                                         const FrameGenCamera& camera, bool scene_cut, float alpha,
                                         bool compute_flow) {
    NIGHTCAP_TRY_VOID(EnsureTargets(real_frame.extent, real_frame.format));
    NIGHTCAP_TRY_VOID(EnsureWarpPipeline(real_frame.format));

    const VkDevice device = device_.device();
    Slot& slot = slots_[submit_index_++ % kSlots];
    if (const VkResult r = vkWaitForFences(device, 1, &slot.fence, VK_TRUE, kFenceTimeoutNs); r != VK_SUCCESS) {
        return VulkanFail("vkWaitForFences(framegen)", r);
    }
    if (slot.timing_pending && timestamp_period_ > 0.0F) {
        std::uint64_t ts[2]{};
        if (vkGetQueryPoolResults(device, slot.timing, 0, 2, sizeof ts, ts, sizeof(std::uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            ts[1] > ts[0]) {
            last_gpu_ms_ = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(timestamp_period_) / 1e6;
        }
        slot.timing_pending = false;
    }

    const std::size_t curr = curr_slot_;
    const std::size_t prev = curr ^ 1U;

    const bool valid_pure3d = camera.pure3d_view != VK_NULL_HANDLE && camera.pure3d_extent.width == extent_.width &&
                              camera.pure3d_extent.height == extent_.height;
    const bool valid_depth =
        camera.depth_view != VK_NULL_HANDLE && camera.depth_extent.width > 0 && camera.depth_extent.height > 0;
    pure3d_views_[curr] = valid_pure3d ? camera.pure3d_view : VK_NULL_HANDLE;
    pure3d_keeps_[curr] = valid_pure3d ? camera.pure3d_keep : std::shared_ptr<const void>{};
    has_pure3d_[curr] = valid_pure3d;
    depth_views_[curr] = valid_depth ? camera.depth_view : VK_NULL_HANDLE;
    depth_keeps_[curr] = valid_depth ? camera.depth_keep : std::shared_ptr<const void>{};
    has_depth_[curr] = valid_depth;

    const bool do_gen = has_prev_ && fg_frame.has_value() && !scene_cut;
    const bool do_flow = has_prev_ && !scene_cut && (do_gen || compute_flow);
    const bool use_pure3d = has_pure3d_[curr] && has_pure3d_[prev];
    const bool use_depth_warp = has_depth_[curr] && has_depth_[prev];

    vkResetDescriptorPool(device, slot.pool, 0);
    VkCommandBuffer cmd = slot.commands;
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);

    vkCmdResetQueryPool(cmd, slot.timing, 0, 2);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, slot.timing, 0);

    if (!aux_in_general_) {
        const VkImage aux_images[] = {luma_[0].image, luma_[1].image, mv_raw_.image, mv_smooth_.image};
        parts::ToGeneral(cmd, aux_images);
        aux_in_general_ = true;
    }

    ImageBarrier(cmd, real_frame.image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_NONE,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    ImageBarrier(cmd, hist_[curr].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_NONE,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy copy{};
    copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.extent = {extent_.width, extent_.height, 1};
    vkCmdCopyImage(cmd, real_frame.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   hist_[curr].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    ImageBarrier(cmd, real_frame.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                 VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    ImageBarrier(cmd, hist_[curr].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // Pass 1: 1/8-res luma downsample (from pure-3D when available so UI never poisons optical flow).
    NIGHTCAP_TRY(luma_set, AllocSet(device, slot.pool, luma_set_layout_));
    parts::Writes writes;
    writes.Sampled(luma_set, 0, linear_, has_pure3d_[curr] ? pure3d_views_[curr] : hist_[curr].view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    writes.Storage(luma_set, 1, luma_[curr].view);

    VkDescriptorSet flow_set = VK_NULL_HANDLE;
    VkDescriptorSet smooth_set = VK_NULL_HANDLE;
    VkDescriptorSet warp_set = VK_NULL_HANDLE;
    if (do_flow) {
        NIGHTCAP_TRY(fs, AllocSet(device, slot.pool, flow_set_layout_));
        flow_set = fs;
        writes.Sampled(flow_set, 0, linear_, luma_[prev].view, VK_IMAGE_LAYOUT_GENERAL);
        writes.Sampled(flow_set, 1, linear_, luma_[curr].view, VK_IMAGE_LAYOUT_GENERAL);
        writes.Storage(flow_set, 2, mv_raw_.view);
        writes.Sampled(flow_set, 3, linear_, has_depth_[curr] ? depth_views_[curr] : luma_[curr].view,
                       has_depth_[curr] ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL);

        NIGHTCAP_TRY(ss, AllocSet(device, slot.pool, smooth_set_layout_));
        smooth_set = ss;
        writes.Sampled(smooth_set, 0, linear_, mv_raw_.view, VK_IMAGE_LAYOUT_GENERAL);
        writes.Storage(smooth_set, 1, mv_smooth_.view);
        writes.Sampled(smooth_set, 2, linear_, has_depth_[curr] ? depth_views_[curr] : luma_[curr].view,
                       has_depth_[curr] ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL);
    }
    if (do_gen) {
        NIGHTCAP_TRY(ws, AllocSet(device, slot.pool, warp_set_layout_));
        warp_set = ws;
        writes.Sampled(warp_set, 0, linear_, hist_[prev].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writes.Sampled(warp_set, 1, linear_, hist_[curr].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writes.Sampled(warp_set, 2, linear_, mv_smooth_.view, VK_IMAGE_LAYOUT_GENERAL);
        writes.Sampled(warp_set, 3, linear_, use_pure3d ? pure3d_views_[prev] : hist_[prev].view,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writes.Sampled(warp_set, 4, linear_, use_pure3d ? pure3d_views_[curr] : hist_[curr].view,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writes.Sampled(warp_set, 5, linear_, use_depth_warp ? depth_views_[prev] : luma_[prev].view,
                       use_depth_warp ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL);
        writes.Sampled(warp_set, 6, linear_, use_depth_warp ? depth_views_[curr] : luma_[curr].view,
                       use_depth_warp ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL);
    }
    writes.Send(device);

    const LumaPush luma_pc{luma_extent_.width, luma_extent_.height};
    const std::uint32_t gx = parts::Groups(luma_extent_.width);
    const std::uint32_t gy = parts::Groups(luma_extent_.height);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, luma_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, luma_pipe_layout_, 0, 1, &luma_set, 0, nullptr);
    vkCmdPushConstants(cmd, luma_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof luma_pc, &luma_pc);
    vkCmdDispatch(cmd, gx, gy, 1);

    if (do_flow) {
        parts::Barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

        FlowPush flow_pc{};
        if (camera.valid && !camera.reset) {
            flow_pc.clip_to_previous = camera.clip_to_previous;
            flow_pc.has_camera = 1U;
        } else {
            for (int i = 0; i < 4; ++i) flow_pc.clip_to_previous[static_cast<std::size_t>(i * 5)] = 1.0F;
            flow_pc.has_camera = 0U;
        }
        flow_pc.width = luma_extent_.width;
        flow_pc.height = luma_extent_.height;
        flow_pc.reset = (camera.valid && camera.reset) ? 1U : 0U;
        flow_pc.max_mv = 0.16F;
        flow_pc.has_depth = has_depth_[curr] ? 1U : 0U;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, flow_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, flow_pipe_layout_, 0, 1, &flow_set, 0, nullptr);
        vkCmdPushConstants(cmd, flow_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof flow_pc, &flow_pc);
        vkCmdDispatch(cmd, gx, gy, 1);

        parts::Barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

        const SmoothPush smooth_pc{luma_extent_.width, luma_extent_.height, has_depth_[curr] ? 1U : 0U};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, smooth_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, smooth_pipe_layout_, 0, 1, &smooth_set, 0,
                                nullptr);
        vkCmdPushConstants(cmd, smooth_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof smooth_pc, &smooth_pc);
        vkCmdDispatch(cmd, gx, gy, 1);

        ImageBarrier(cmd, mv_smooth_.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    if (do_gen) {
        ImageBarrier(cmd, fg_frame->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        VkRenderingAttachmentInfo color_att{};
        color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color_att.imageView = fg_frame->view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo rend{};
        rend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rend.renderArea = {{0, 0}, extent_};
        rend.layerCount = 1;
        rend.colorAttachmentCount = 1;
        rend.pColorAttachments = &color_att;
        vkCmdBeginRendering(cmd, &rend);
        const VkViewport vp{0.0F, static_cast<float>(extent_.height), static_cast<float>(extent_.width),
                            -static_cast<float>(extent_.height), 0.0F, 1.0F};
        const VkRect2D sc{{0, 0}, extent_};
        const WarpPush warp_pc{
            alpha, 0.0F, 0.025F, 0.08F,
            use_pure3d ? 1.0F : 0.0F,
            use_depth_warp ? 1.0F : 0.0F,
            0.0F,
            SharpWarpEnabled() ? 1.0F : 0.0F,
            0.0F, 0.0F,
            1.0F / static_cast<float>(extent_.width),
            1.0F / static_cast<float>(extent_.height)};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, warp_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, warp_pipe_layout_, 0, 1, &warp_set, 0, nullptr);
        vkCmdPushConstants(cmd, warp_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof warp_pc, &warp_pc);
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        ImageBarrier(cmd, fg_frame->image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    }

    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, slot.timing, 1);
    slot.timing_pending = true;
    if (const VkResult r = vkEndCommandBuffer(cmd); r != VK_SUCCESS) {
        return VulkanFail("vkEndCommandBuffer(framegen)", r);
    }

    std::array<VkSemaphoreSubmitInfo, 2> waits{};
    std::uint32_t wait_count = 1;
    waits[0].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    waits[0].semaphore = real_frame.rendered;
    waits[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    if (do_gen) {
        waits[1].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        waits[1].semaphore = fg_frame->acquired;
        waits[1].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        wait_count = 2;
    }

    std::array<VkSemaphoreSubmitInfo, 3> signals{};
    std::uint32_t signal_count = 1;
    signals[0].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    signals[0].semaphore = slot.real_done;
    signals[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    std::uint64_t tl_value = 0;
    if (do_gen) {
        signals[1].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signals[1].semaphore = slot.fg_done;
        signals[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        tl_value = ++timeline_->value;
        signals[2].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signals[2].semaphore = timeline_->semaphore;
        signals[2].value = tl_value;
        signals[2].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        signal_count = 3;
    }

    VkCommandBufferSubmitInfo cb_submit{};
    cb_submit.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cb_submit.commandBuffer = cmd;
    VkSubmitInfo2 submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.waitSemaphoreInfoCount = wait_count;
    submit.pWaitSemaphoreInfos = waits.data();
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cb_submit;
    submit.signalSemaphoreInfoCount = signal_count;
    submit.pSignalSemaphoreInfos = signals.data();

    vkResetFences(device, 1, &slot.fence);
    if (const VkResult r = vkQueueSubmit2(device_.queue(), 1, &submit, slot.fence); r != VK_SUCCESS) {
        vkDestroyFence(device, slot.fence, nullptr);
        VkFenceCreateInfo signaled{};
        signaled.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        signaled.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (vkCreateFence(device, &signaled, nullptr, &slot.fence) != VK_SUCCESS) slot.fence = VK_NULL_HANDLE;
        return VulkanFail("vkQueueSubmit2(framegen)", r);
    }

    curr_slot_ ^= 1U;
    has_prev_ = true;

    FrameGenOutput out;
    out.real_ready = slot.real_done;
    if (do_gen) {
        out.fg_ready = slot.fg_done;
        out.timeline = timeline_->semaphore;
        out.timeline_value = tl_value;
        out.timeline_owner = timeline_;
        out.generated = true;
    }
    return out;
}

Result<FrameGenOutput> FrameGen::SynthesizeExtra(const graphics::VulkanSwapchain::Frame& fg_frame, float alpha,
                                                 bool extrapolate, std::array<float, 2> mouse_mv) {
    if (!has_prev_ || hist_[0].image == VK_NULL_HANDLE || warp_pipeline_ == VK_NULL_HANDLE) {
        return fail("FrameGen::SynthesizeExtra has no history");
    }
    const VkDevice device = device_.device();
    Slot& slot = slots_[submit_index_++ % kSlots];
    if (const VkResult r = vkWaitForFences(device, 1, &slot.fence, VK_TRUE, kFenceTimeoutNs); r != VK_SUCCESS) {
        return VulkanFail("vkWaitForFences(framegen-extra)", r);
    }
    if (slot.timing_pending && timestamp_period_ > 0.0F) {
        std::uint64_t ts[2]{};
        if (vkGetQueryPoolResults(device, slot.timing, 0, 2, sizeof ts, ts, sizeof(std::uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            ts[1] > ts[0]) {
            last_gpu_ms_ = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(timestamp_period_) / 1e6;
        }
        slot.timing_pending = false;
    }

    // Process() flipped curr_slot_ at the end, so last_curr is curr_slot_ ^ 1U.
    const std::size_t last_curr = curr_slot_ ^ 1U;
    const std::size_t last_prev = curr_slot_;
    const bool use_pure3d = has_pure3d_[last_curr] && has_pure3d_[last_prev];
    const bool use_depth_warp = has_depth_[last_curr] && has_depth_[last_prev];

    vkResetDescriptorPool(device, slot.pool, 0);
    VkCommandBuffer cmd = slot.commands;
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);

    NIGHTCAP_TRY(warp_set, AllocSet(device, slot.pool, warp_set_layout_));
    parts::Writes writes;
    writes.Sampled(warp_set, 0, linear_, hist_[last_prev].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    writes.Sampled(warp_set, 1, linear_, hist_[last_curr].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    writes.Sampled(warp_set, 2, linear_, mv_smooth_.view, VK_IMAGE_LAYOUT_GENERAL);
    writes.Sampled(warp_set, 3, linear_, use_pure3d ? pure3d_views_[last_prev] : hist_[last_prev].view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    writes.Sampled(warp_set, 4, linear_, use_pure3d ? pure3d_views_[last_curr] : hist_[last_curr].view,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    writes.Sampled(warp_set, 5, linear_, use_depth_warp ? depth_views_[last_prev] : luma_[last_prev].view,
                   use_depth_warp ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL);
    writes.Sampled(warp_set, 6, linear_, use_depth_warp ? depth_views_[last_curr] : luma_[last_curr].view,
                   use_depth_warp ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL);
    writes.Send(device);

    ImageBarrier(cmd, fg_frame.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    VkRenderingAttachmentInfo color_att{};
    color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color_att.imageView = fg_frame.view;
    color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo rend{};
    rend.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rend.renderArea = {{0, 0}, extent_};
    rend.layerCount = 1;
    rend.colorAttachmentCount = 1;
    rend.pColorAttachments = &color_att;
    vkCmdBeginRendering(cmd, &rend);
    const VkViewport vp{0.0F, static_cast<float>(extent_.height), static_cast<float>(extent_.width),
                        -static_cast<float>(extent_.height), 0.0F, 1.0F};
    const VkRect2D sc{{0, 0}, extent_};
    const WarpPush warp_pc{
        alpha, 0.0F, 0.025F, 0.08F,
        use_pure3d ? 1.0F : 0.0F,
        use_depth_warp ? 1.0F : 0.0F,
        extrapolate ? 1.0F : 0.0F,
        SharpWarpEnabled() ? 1.0F : 0.0F,
        mouse_mv[0], mouse_mv[1],
        1.0F / static_cast<float>(extent_.width),
        1.0F / static_cast<float>(extent_.height)};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, warp_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, warp_pipe_layout_, 0, 1, &warp_set, 0, nullptr);
    vkCmdPushConstants(cmd, warp_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof warp_pc, &warp_pc);
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
    ImageBarrier(cmd, fg_frame.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);

    if (const VkResult r = vkEndCommandBuffer(cmd); r != VK_SUCCESS) {
        return VulkanFail("vkEndCommandBuffer(framegen-extra)", r);
    }

    VkSemaphoreSubmitInfo wait{};
    wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    wait.semaphore = fg_frame.acquired;
    wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    const std::uint64_t tl_value = ++timeline_->value;
    VkSemaphoreSubmitInfo signals[2]{};
    signals[0].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    signals[0].semaphore = slot.fg_done;
    signals[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    signals[1].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    signals[1].semaphore = timeline_->semaphore;
    signals[1].value = tl_value;
    signals[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkCommandBufferSubmitInfo cb_submit{};
    cb_submit.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cb_submit.commandBuffer = cmd;
    VkSubmitInfo2 submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &wait;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cb_submit;
    submit.signalSemaphoreInfoCount = 2;
    submit.pSignalSemaphoreInfos = signals;

    vkResetFences(device, 1, &slot.fence);
    if (const VkResult r = vkQueueSubmit2(device_.queue(), 1, &submit, slot.fence); r != VK_SUCCESS) {
        vkDestroyFence(device, slot.fence, nullptr);
        VkFenceCreateInfo signaled{};
        signaled.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        signaled.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (vkCreateFence(device, &signaled, nullptr, &slot.fence) != VK_SUCCESS) slot.fence = VK_NULL_HANDLE;
        return VulkanFail("vkQueueSubmit2(framegen-extra)", r);
    }

    FrameGenOutput out;
    out.fg_ready = slot.fg_done;
    out.timeline = timeline_->semaphore;
    out.timeline_value = tl_value;
    out.timeline_owner = timeline_;
    out.generated = true;
    return out;
}

}  // namespace nightcap::upscale
