// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nightcap/metal/command.h"

#include <atomic>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <utility>

#include "buffer_twin.h"
#include "command_state.h"
#include "gpu_timing.h"
#include "hd530_mods.h"
#include "nightcap/perf/trace.h"
#include "nightcap/graphics/pacing.h"
#include "nightcap/graphics/vulkan_present_mode.h"

namespace nightcap::metal {

using graphics::VulkanFail;

namespace {

VkImageMemoryBarrier2 LayoutBarrier(const Texture& texture, VkImageLayout from, VkImageLayout layout) {
    const bool discard = from == VK_IMAGE_LAYOUT_UNDEFINED;
    const bool present = layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = discard ? 0 : VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = present ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = present ? 0 : VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.oldLayout = from;
    barrier.newLayout = layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = texture.image();
    barrier.subresourceRange = {texture.format().aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    return barrier;
}

void Barriers(VkCommandBuffer commands, std::span<const VkImageMemoryBarrier2> barriers) {
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(barriers.size());
    dependency.pImageMemoryBarriers = barriers.data();
    vkCmdPipelineBarrier2(commands, &dependency);
}

}  // namespace

void Transition(LayoutBook& layouts, VkCommandBuffer commands, Texture& texture, VkImageLayout layout) {
    LayoutBook::Page& page = layouts.Of(texture);
    if (page.leaves == layout) return;
    const VkImageMemoryBarrier2 barrier = LayoutBarrier(texture, page.leaves, layout);
    Barriers(commands, {&barrier, 1});
    page.leaves = layout;
    texture.set_recorded_layout(layout);
}

void Barrier(VkCommandBuffer commands, VkPipelineStageFlags2 from, VkPipelineStageFlags2 to) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = from;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = to;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
}

void CommandBuffer::State::OrderCopy(const Buffer* reads, const Buffer* writes) {
    // An upload burst reads a few staging buffers many times; past this many
    // distinct ones, one barrier is cheaper than the searches.
    constexpr std::size_t kTracked = 1024;
    const auto has = [](const std::vector<const Buffer*>& seen, const Buffer* buffer) {
        return buffer != nullptr && std::ranges::find(seen, buffer) != seen.end();
    };
    if (has(copy_writes, reads) || has(copy_writes, writes) || has(copy_reads, writes) ||
        copy_reads.size() + copy_writes.size() >= kTracked) {
        Barrier(submission.recording.commands, VK_PIPELINE_STAGE_2_COPY_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        copy_reads.clear();
        copy_writes.clear();
    }
    if (reads != nullptr && !has(copy_reads, reads)) copy_reads.push_back(reads);
    if (writes != nullptr && !has(copy_writes, writes)) copy_writes.push_back(writes);
}

void CommandBuffer::State::FlushCopies() {
    // Only what copies wrote can be read stale; reads stay tracked for the next copy.
    if (copy_writes.empty()) return;
    Barrier(submission.recording.commands, VK_PIPELINE_STAGE_2_COPY_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    copy_reads.clear();
    copy_writes.clear();
}

void FrameRecording::Use(const std::shared_ptr<Texture>& texture, VkImageLayout layout) {
    auto* const state = static_cast<CommandBuffer::State*>(state_);
    state->Transition(commands_, *texture, layout);
    state->Touch(texture);
}

namespace {

VkAttachmentLoadOp LoadOp(LoadAction action) {
    switch (action) {
    case LoadAction::kLoad: return VK_ATTACHMENT_LOAD_OP_LOAD;
    case LoadAction::kClear: return VK_ATTACHMENT_LOAD_OP_CLEAR;
    case LoadAction::kDontCare: break;
    }
    return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
}

bool Resolves(StoreAction action) {
    return action == StoreAction::kMultisampleResolve || action == StoreAction::kStoreAndMultisampleResolve;
}

}  // namespace

struct CommandQueue::Shared {
    std::shared_ptr<Device> device;
    std::unique_ptr<DescriptorCache> cache;
    std::mutex lock;
    std::condition_variable wake;
    std::deque<Submission> pending;
    std::vector<Recording> idle;
    // Each submit signals the next value; taken under the device's queue lock.
    VkSemaphore timeline = VK_NULL_HANDLE;
    std::uint64_t last_value = 0;
    // Submitted ahead of commands that use copies no barrier orders yet (see copy_order.h).
    VkCommandPool order_pool = VK_NULL_HANDLE;
    VkCommandBuffer order_copies = VK_NULL_HANDLE;
    std::thread worker;
    std::mutex joining;
    bool stopping = false;
    bool on_worker = false;

    void Stop() {
        {
            const std::lock_guard guard(lock);
            stopping = true;
        }
        wake.notify_all();
        const std::lock_guard guard(joining);
        if (!worker.joinable()) return;
        if (worker.get_id() == std::this_thread::get_id()) {
            worker.detach();
        } else {
            worker.join();
        }
    }

    static std::mutex& LiveLock() {
        static auto* const live_lock = new std::mutex;
        return *live_lock;
    }
    static std::vector<std::weak_ptr<Shared>>& Live() {
        static auto* const live = new std::vector<std::weak_ptr<Shared>>;
        return *live;
    }

    static void Register(const std::shared_ptr<Shared>& shared) {
        static std::once_flag hooked;
        std::call_once(hooked, [] { std::atexit(&Shared::StopAll); });
        const std::lock_guard guard(LiveLock());
        std::erase_if(Live(), [](const std::weak_ptr<Shared>& queue) { return queue.expired(); });
        Live().push_back(shared);
    }

    static void StopAll() {
        std::vector<std::shared_ptr<Shared>> queues;
        {
            const std::lock_guard guard(LiveLock());
            for (const std::weak_ptr<Shared>& queue : Live()) {
                if (std::shared_ptr<Shared> held = queue.lock()) queues.push_back(std::move(held));
            }
        }
        for (const std::shared_ptr<Shared>& queue : queues) queue->Stop();
    }

    ~Shared() {
        const VkDevice vk = device->vulkan().device();
        for (Recording& recording : idle) Destroy(vk, recording);
        if (timeline != VK_NULL_HANDLE) vkDestroySemaphore(vk, timeline, nullptr);
        if (order_pool != VK_NULL_HANDLE) vkDestroyCommandPool(vk, order_pool, nullptr);
    }

    Result<void> RecordOrderCopies() {
        const VkDevice vk = device->vulkan().device();
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.queueFamilyIndex = device->vulkan().queue_family();
        if (const VkResult result = vkCreateCommandPool(vk, &pool, nullptr, &order_pool); result != VK_SUCCESS) {
            return VulkanFail("vkCreateCommandPool", result);
        }
        VkCommandBufferAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocate.commandPool = order_pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        if (const VkResult result = vkAllocateCommandBuffers(vk, &allocate, &order_copies); result != VK_SUCCESS) {
            return VulkanFail("vkAllocateCommandBuffers", result);
        }
        // Recorded once; any number of submits may hold it at a time.
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
        if (const VkResult result = vkBeginCommandBuffer(order_copies, &begin); result != VK_SUCCESS) {
            return VulkanFail("vkBeginCommandBuffer", result);
        }
        Barrier(order_copies, VK_PIPELINE_STAGE_2_COPY_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        if (const VkResult result = vkEndCommandBuffer(order_copies); result != VK_SUCCESS) {
            return VulkanFail("vkEndCommandBuffer", result);
        }
        return {};
    }

    static void Destroy(VkDevice vk, Recording& recording) {
        if (recording.timing != VK_NULL_HANDLE) vkDestroyQueryPool(vk, recording.timing, nullptr);
        vkDestroyCommandPool(vk, recording.pool, nullptr);
    }

    Result<Recording> Take() {
        {
            const std::lock_guard guard(lock);
            if (!idle.empty()) {
                Recording recording = std::move(idle.back());
                idle.pop_back();
                return recording;
            }
        }
        const VkDevice vk = device->vulkan().device();
        Recording recording;
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.queueFamilyIndex = device->vulkan().queue_family();
        if (const VkResult result = vkCreateCommandPool(vk, &pool, nullptr, &recording.pool); result != VK_SUCCESS) {
            return VulkanFail("vkCreateCommandPool", result);
        }
        VkCommandBufferAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocate.commandPool = recording.pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        if (const VkResult result = vkAllocateCommandBuffers(vk, &allocate, &recording.commands);
            result != VK_SUCCESS) {
            vkDestroyCommandPool(vk, recording.pool, nullptr);
            return VulkanFail("vkAllocateCommandBuffers", result);
        }
        recording.timing = gpu_timing::MakePool(device->vulkan());
        return recording;
    }

    // Under the device's queue lock; this queue's own lock is never held around that one.
    template <typename Fill>
    Result<VkCommandBuffer> RecordAside(Recording& into, Fill fill) {
        NIGHTCAP_TRY(recording, Take());
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkResult result = vkBeginCommandBuffer(recording.commands, &begin);
        if (result == VK_SUCCESS) {
            fill(recording.commands);
            result = vkEndCommandBuffer(recording.commands);
        }
        const VkCommandBuffer commands = recording.commands;
        into = std::move(recording);
        if (result != VK_SUCCESS) return VulkanFail("vkBeginCommandBuffer", result);
        return commands;
    }

    Result<VkCommandBuffer> RecordFixes(Submission& submission, std::span<const VkImageMemoryBarrier2> barriers) {
        return RecordAside(submission.fixup, [&](VkCommandBuffer commands) { Barriers(commands, barriers); });
    }

    // A load runs thousands of uploads at once; each pool keeps the driver
    // memory it grew to, so only a few are kept for the next frames.
    static constexpr std::size_t kIdleKept = 16;

    void Recycle(Recording recording) {
        const VkDevice vk = device->vulkan().device();
        bool keep = false;
        {
            const std::lock_guard guard(lock);
            keep = idle.size() < kIdleKept;
        }
        if (keep) {
            // Outside the lock, which every commit takes.
            vkResetCommandPool(vk, recording.pool, 0);
            const std::lock_guard guard(lock);
            idle.push_back(std::move(recording));
            return;
        }
        Destroy(vk, recording);
    }

    void Run() {
        for (;;) {
            Submission submission;
            {
                std::unique_lock guard(lock);
                wake.wait(guard, [this] { return stopping || !pending.empty(); });
                if (pending.empty()) return;
                submission = std::move(pending.front());
                pending.pop_front();
            }
            bool done = submission.submitted;
            if (done) {
                const perf::TraceScope zone(perf::ActiveProfileTrace(), "gpu work (fence wait)", "gpu");
                VkSemaphoreWaitInfo wait{};
                wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                wait.semaphoreCount = 1;
                wait.pSemaphores = &timeline;
                wait.pValues = &submission.value;
                done = vkWaitSemaphores(device->vulkan().device(), &wait, UINT64_MAX) == VK_SUCCESS;
            }
            const std::uint64_t fence_ns = graphics::pacing::Now();
            if (done) gpu_timing::Collect(device->vulkan().device(), submission.recording.timing, submission.presents);
            if (done && submission.trace) submission.trace->Print();
            submission.trace.reset();
            submission.keep.clear();
            submission.completion->Set(done ? CommandStatus::kCompleted : CommandStatus::kError);
            for (const std::function<void()>& handler : submission.handlers) handler();
            submission.handlers.clear();
            submission.completion->Finish();
            if (submission.submitted)
                graphics::pacing::GpuDone(submission.submitted_ns, fence_ns, graphics::pacing::Now());
            // After the handlers: the client frees its upload staging buffers in
            // them, and destroying a spare pool can take a while.
            Recycle(std::move(submission.recording));
            if (submission.fixup.pool != VK_NULL_HANDLE) Recycle(std::move(submission.fixup));
            if (submission.twins.pool != VK_NULL_HANDLE) Recycle(std::move(submission.twins));
        }
    }
};

CommandBuffer::CommandBuffer(std::unique_ptr<State> state) : state_(std::move(state)), tape_(state_->recorder.get()) {}

CommandBuffer::~CommandBuffer() {
    if (state_->recorder != nullptr) {
        if (!state_->committed) state_->recorder->Drop();
        return;
    }
    if (state_->committed) return;
    for (const LayoutBook::Page& page : state_->layouts.pages()) {
        page.texture->set_recorded_layout(page.texture->submitted_layout());
    }
    state_->queue->Recycle(std::move(state_->submission.recording));
}

Result<void> CommandBuffer::BeginRenderPass(const RenderPass& pass) {
    if (state_->committed || state_->in_pass) return fail("the command buffer cannot start a render pass now");
    if (Recorder* const tape = state_->recorder.get()) {
        bool any = false;
        const auto usable = [&any](const Attachment& attachment) -> Result<void> {
            if (attachment.texture == nullptr) return {};
            any = true;
            if (!attachment.texture->IsLive()) return fail(kDrawableGone);
            if (attachment.texture->AttachmentView(attachment.level, attachment.slice) == VK_NULL_HANDLE) {
                return fail("a render pass attachment names a level or slice it lacks");
            }
            if (Resolves(attachment.store) && attachment.resolve_texture != nullptr &&
                attachment.resolve_texture->AttachmentView(0, 0) == VK_NULL_HANDLE) {
                return fail("a resolve texture cannot be rendered to");
            }
            return {};
        };
        for (const Attachment& attachment : pass.colors) NIGHTCAP_TRY_VOID(usable(attachment));
        NIGHTCAP_TRY_VOID(usable(pass.depth));
        NIGHTCAP_TRY_VOID(usable(pass.stencil));
        if (!any) return fail("a render pass needs an attachment");
        state_->in_pass = true;
        tape->Call("renderCommandEncoderWithDescriptor",
                   [pass](CommandBuffer& to) { return to.BeginRenderPass(pass); });
        return {};
    }
    const VkCommandBuffer commands = state_->submission.recording.commands;
    PassState& recorded = *state_->pass_state;
    recorded = {};
    if (const int rate = GetHd530Mods().shadow_rate;
        rate > 1 && pass.depth.texture != nullptr &&
        (pass.stencil.texture == nullptr || pass.stencil.texture == pass.depth.texture)) {
        bool has_color = false;
        for (const Attachment& a : pass.colors) has_color = has_color || (a.texture != nullptr);
        if (!has_color) {
            Texture& dtex = *pass.depth.texture;
            const TextureDescriptor& td = dtex.descriptor();
            const bool is_shadow =
                td.storage == StorageMode::kPrivate && td.mip_levels == 1 &&
                dtex.asked().width == dtex.asked().height && dtex.asked().width >= 1024 &&
                (dtex.format().aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                (dtex.format().aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0;
            if (is_shadow && state_->LayoutOf(dtex) != VK_IMAGE_LAYOUT_UNDEFINED &&
                (ShadowFrameCounter() % static_cast<std::uint64_t>(rate)) != 0) {
                static std::atomic<bool> told_shadow_cache{false};
                if (!told_shadow_cache.exchange(true)) {
                    std::fprintf(stderr, "[nightcap-mod] Half-Rate Shadow Caching active (1/%d frames)\n", rate);
                }
                recorded.skip_pass = true;
                state_->scene = {};
                state_->in_pass = true;
                return {};
            }
        }
    }
    VkExtent2D area{UINT32_MAX, UINT32_MAX};
    VkExtent2D asked{UINT32_MAX, UINT32_MAX};
    bool any = false;
    std::vector<const Texture*>& targets = recorded.targets;
    for (const Attachment& attachment : pass.colors) targets.push_back(attachment.texture.get());
    targets.push_back(pass.depth.texture.get());
    targets.push_back(pass.stencil.texture.get());
    std::erase(targets, nullptr);
    const State::Held held = state_->HoldDrawables(targets);
    if (!held.live) return fail(kDrawableGone);

    const auto prepare = [&](const Attachment& attachment, VkImageLayout layout,
                             VkRenderingAttachmentInfo& info) -> Result<void> {
        Texture& texture = *attachment.texture;
        if (!texture.IsLive()) return fail(kDrawableGone);
        info.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        info.imageView = texture.AttachmentView(attachment.level, attachment.slice);
        if (info.imageView == VK_NULL_HANDLE) return fail("a render pass attachment names a level or slice it lacks");
        info.imageLayout = layout;
        // Loading an image that was never drawn to is undefined in Vulkan.
        info.loadOp = attachment.load == LoadAction::kLoad && state_->LayoutOf(texture) == VK_IMAGE_LAYOUT_UNDEFINED
                          ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                          : LoadOp(attachment.load);
        info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        state_->Transition(commands, texture, layout);
        state_->Touch(attachment.texture);
        if (Resolves(attachment.store) && attachment.resolve_texture != nullptr) {
            Texture& resolve = *attachment.resolve_texture;
            info.resolveImageView = resolve.AttachmentView(0, 0);
            if (info.resolveImageView == VK_NULL_HANDLE) return fail("a resolve texture cannot be rendered to");
            info.resolveMode = (texture.format().aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0
                                   ? VK_RESOLVE_MODE_AVERAGE_BIT
                                   : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            info.resolveImageLayout = layout;
            state_->Transition(commands, resolve, layout);
            state_->Touch(attachment.resolve_texture);
        }
        const VkExtent3D extent = texture.LevelExtent(attachment.level);
        area.width = std::min(area.width, extent.width);
        area.height = std::min(area.height, extent.height);
        asked.width = std::min(asked.width, std::max(texture.asked().width >> attachment.level, 1U));
        asked.height = std::min(asked.height, std::max(texture.asked().height >> attachment.level, 1U));
        recorded.samples = static_cast<VkSampleCountFlagBits>(texture.descriptor().sample_count);
        any = true;
        return {};
    };

    auto& colors = recorded.colors;
    std::uint32_t& color_count = recorded.color_count;
    for (std::size_t i = 0; i < pass.colors.size(); ++i) {
        const Attachment& attachment = pass.colors[i];
        colors[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        if (attachment.texture == nullptr) continue;
        NIGHTCAP_TRY_VOID(prepare(attachment, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, colors[i]));
        for (std::size_t c = 0; c < 4; ++c)
            colors[i].clearValue.color.float32[c] = static_cast<float>(attachment.clear[c]);
        recorded.formats[i] = attachment.texture->format().format;
        color_count = static_cast<std::uint32_t>(i) + 1;
    }
    VkRenderingAttachmentInfo& depth = recorded.depth;
    VkRenderingAttachmentInfo& stencil = recorded.stencil;
    if (pass.depth.texture != nullptr) {
        NIGHTCAP_TRY_VOID(prepare(pass.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, depth));
        depth.clearValue.depthStencil.depth = static_cast<float>(pass.depth.clear[0]);
        recorded.depth_format = pass.depth.texture->format().format;
    }
    if (pass.stencil.texture != nullptr) {
        NIGHTCAP_TRY_VOID(prepare(pass.stencil, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, stencil));
        stencil.clearValue.depthStencil.stencil = pass.stencil.clear_stencil;
        recorded.stencil_format = pass.stencil.texture->format().format;
    }
    if (!any) return fail("a render pass needs an attachment");
    if (state_->trace.on()) {
        state_->trace.Begin(pass);
        state_->trace.Start(state_->submission.recording.commands, state_->device->vulkan());
    }
    recorded.has_depth = pass.depth.texture != nullptr;
    recorded.has_stencil = pass.stencil.texture != nullptr;
    recorded.area = area;
    recorded.asked = asked;
    state_->scene = {};
    if (SceneUpscaling() || SceneSharpening() || SceneSmaa()) {
        state_->scene.color = pass.colors[0].texture;
        state_->scene.depth = pass.depth.texture;
        // In the client's units: a target made below full size reads as one the scene drew part of.
        state_->scene.area = asked;
        // Sharpening alone must not jitter: nothing would undo it.
        const std::optional<SceneJitter> jitter = SceneUpscaling() && pass.depth.texture != nullptr
                                                      ? state_->device->upscaler().PassJitter(asked)
                                                      : std::nullopt;
        if (jitter) {
            state_->scene.jitter = jitter->offset;
            state_->scene.mip_bias = jitter->mip_bias;
        }
    }

    // Each encoder starts from Metal's defaults, with nothing bound.
    state_->render = {};
    state_->render.viewport = {0.0, 0.0, static_cast<double>(area.width), static_cast<double>(area.height), 0.0, 1.0};
    state_->render.scissor.extent = area;
    (*state_->bindings)[static_cast<std::size_t>(air::Stage::kVertex)].Clear();
    (*state_->bindings)[static_cast<std::size_t>(air::Stage::kFragment)].Clear();
    state_->in_pass = true;
    ++state_->counts.passes;
    if (recorded.color_count == 0) ++state_->counts.depth_passes;
    return {};
}

Result<void> CommandBuffer::State::BeginRendering() {
    PassState& pass = *pass_state;
    EmittedState& emitted = *emitted_state;
    const Held held = HoldDrawables(pass.targets);
    if (!held.live) {
        broken = true;
        return fail(kDrawableGone);
    }
    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea.extent = pass.area;
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = pass.color_count;
    rendering.pColorAttachments = pass.colors.data();
    if (pass.has_depth) rendering.pDepthAttachment = &pass.depth;
    if (pass.has_stencil) rendering.pStencilAttachment = &pass.stencil;
    const VkCommandBuffer commands = submission.recording.commands;
    FlushCopies();
    vkCmdBeginRendering(commands, &rendering);
    pass.rendering = true;
    for (VkRenderingAttachmentInfo& info : pass.colors) {
        if (info.imageView != VK_NULL_HANDLE) info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    }
    pass.depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    pass.stencil.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    if (!emitted.blend_constants) {
        const float no_blend_colour[4] = {};
        vkCmdSetBlendConstants(commands, no_blend_colour);
        emitted.blend_constants = true;
    }
    return {};
}

void CommandBuffer::State::StopRendering() {
    PassState& pass = *pass_state;
    if (!pass.rendering) return;
    vkCmdEndRendering(submission.recording.commands);
    pass.rendering = false;
}

void CommandBuffer::EndRenderPass() {
    if (!state_->in_pass) return;
    state_->in_pass = false;
    if (Recorder* const tape = state_->recorder.get()) {
        tape->Mark(Op::kEndPass);
        return;
    }
    PassState& pass = *state_->pass_state;
    if (pass.skip_pass) {
        pass.skip_pass = false;
        return;
    }
    if (!pass.rendering && !state_->broken) {
        const Result<void> cleared = state_->BeginRendering();
        if (!cleared) state_->broken = true;
    }
    state_->StopRendering();
    const State::Held held = state_->HoldDrawables();
    if (state_->trace.on()) {
        state_->trace.Stop(state_->submission.recording.commands);
        state_->trace.End(pass.reads.items());
    }
    if (state_->scene.color != nullptr) state_->device->upscaler().PassEnded(state_->scene);
    state_->scene = {};
    if (!held.live || state_->broken) return;
    const VkCommandBuffer commands = state_->submission.recording.commands;
    for (std::shared_ptr<Texture>& texture : pass.reads.items()) {
        // One the pass also renders to stays as the pass needs it.
        if (std::find(pass.targets.begin(), pass.targets.end(), texture.get()) != pass.targets.end()) continue;
        state_->Transition(commands, *texture, ShaderImageLayout(*texture));
        state_->Touch(std::move(texture));
    }
    pass.reads.Clear();
}

Result<VkExtent3D> RegionFits(const Texture& texture, const TextureRegion& region) {
    if (texture.is_drawable()) return fail("a drawable's texture cannot be copied");
    if (region.level >= texture.descriptor().mip_levels || region.slice >= texture.layers()) {
        return fail("the copy names a level or slice the texture lacks");
    }
    const VkExtent3D level = texture.LevelExtent(region.level);
    const PixelFormat& format = texture.format();
    const auto blocks = [](std::uint32_t size, std::uint32_t block) { return (size + block - 1) / block * block; };
    const auto inside = [](std::int32_t origin, std::uint32_t size, std::uint32_t limit) {
        return origin >= 0 && size > 0 && static_cast<std::uint64_t>(origin) + size <= limit;
    };
    if (!inside(region.origin.x, region.size.width, blocks(level.width, format.block_width)) ||
        !inside(region.origin.y, region.size.height, blocks(level.height, format.block_height)) ||
        !inside(region.origin.z, region.size.depth, level.depth)) {
        return fail("the copy region " + std::to_string(region.origin.x) + "," + std::to_string(region.origin.y) + "," +
                    std::to_string(region.origin.z) + " " + std::to_string(region.size.width) + "x" +
                    std::to_string(region.size.height) + "x" + std::to_string(region.size.depth) + " at level " +
                    std::to_string(region.level) + " is outside the texture's " + std::to_string(level.width) + "x" +
                    std::to_string(level.height) + "x" + std::to_string(level.depth) + " (format " +
                    std::to_string(static_cast<int>(format.format)) + ")");
    }
    const auto clamp = [](std::int32_t origin, std::uint32_t size, std::uint32_t limit) {
        return std::min(size, limit - static_cast<std::uint32_t>(origin));
    };
    return VkExtent3D{
        clamp(region.origin.x, region.size.width, level.width),
        clamp(region.origin.y, region.size.height, level.height), region.size.depth};
}

Result<VkBufferImageCopy> CommandBuffer::CopyRegion(const Buffer& buffer, std::uint64_t offset,
                                                    std::uint32_t bytes_per_row, const Texture& texture,
                                                    const TextureRegion& region) const {
    if (state_->committed || state_->in_pass) return fail("the command buffer cannot copy now");
    // A scaled image has fewer texels per row than the client's bytes_per_row describes.
    if (texture.scaled()) return fail("a render target drawn below full size cannot be copied to or from a buffer");
    NIGHTCAP_TRY(extent, RegionFits(texture, region));
    const PixelFormat& format = texture.format();
    const std::uint64_t tight = LevelBytes(format, region.size.width, 1);
    const std::uint64_t pitch = bytes_per_row == 0 ? tight : bytes_per_row;
    const std::uint64_t rows = (std::uint64_t{region.size.height} + format.block_height - 1) / format.block_height;
    if (pitch < tight || pitch % format.block_bytes != 0) return fail("the copy's row pitch does not fit its rows");
    const std::uint64_t needed = pitch * rows * region.size.depth;
    if (offset > buffer.length() || needed > buffer.length() - offset) return fail("the copy does not fit the buffer");

    VkBufferImageCopy copy{};
    copy.bufferOffset = offset;
    copy.bufferRowLength = static_cast<std::uint32_t>(pitch / format.block_bytes) * format.block_width;
    copy.imageSubresource = {format.aspects, region.level, region.slice, 1};
    copy.imageOffset = region.origin;
    copy.imageExtent = extent;
    return copy;
}

Result<void> CommandBuffer::CopyBufferToTexture(std::shared_ptr<Buffer> buffer, std::uint64_t offset,
                                                std::uint32_t bytes_per_row, std::shared_ptr<Texture> texture,
                                                const TextureRegion& region) {
    perf::TraceScope zone(perf::ActiveProfileTrace(), "record texture upload", "metal");
    if (perf::ActiveProfileTrace() != nullptr) {
        // Which texture, its shape, the region and its layout, packed 16 bits a field.
        const TextureDescriptor& d = texture->descriptor();
        const auto pack = [](std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t e) {
            return static_cast<std::int64_t>((a & 0xFFFF) | (b & 0xFFFF) << 16 | (c & 0xFFFF) << 32 |
                                             (e & 0x7FFF) << 48);
        };
        zone.Arg("texture", static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(texture.get())));
        zone.Arg("whd_type",
                 pack(d.width, d.height, std::max(d.depth, d.array_length), static_cast<std::uint64_t>(d.type)));
        zone.Arg("region_level", pack(region.size.width, region.size.height, region.size.depth, region.level));
        zone.Arg("format_bpr",
                 pack(d.pixel_format, bytes_per_row & 0xFFFF, bytes_per_row >> 16, buffer->length() >> 20));
    }
    NIGHTCAP_TRY(copy, CopyRegion(*buffer, offset, bytes_per_row, *texture, region));
    if (Recorder* const tape = state_->recorder.get()) {
        tape->Call("copyFromBuffer:toTexture:", [buffer = std::move(buffer), offset, bytes_per_row,
                                                 texture = std::move(texture), region](CommandBuffer& to) {
            return to.CopyBufferToTexture(buffer, offset, bytes_per_row, texture, region);
        });
        return {};
    }
    const State::Held held = state_->HoldDrawables();
    if (!held.live) return fail(kDrawableGone);
    const PixelFormat& format = texture->format();
    const std::uint64_t pitch = std::uint64_t{copy.bufferRowLength} / format.block_width * format.block_bytes;
    const std::uint64_t rows = (std::uint64_t{region.size.height} + format.block_height - 1) / format.block_height;
    NIGHTCAP_TRY(source, state_->uploads.Stage(state_->device, buffer, offset, pitch * rows * region.size.depth,
                                               std::lcm(std::uint64_t{16}, std::uint64_t{format.block_bytes}),
                                               state_->submission.keep));
    copy.bufferOffset = source.offset;
    const VkCommandBuffer commands = state_->submission.recording.commands;
    state_->OrderCopy(buffer.get(), nullptr);
    state_->copies.Use(*buffer, false);
    if (buffer->on_gpu()) state_->copies.Copied(buffer.get(), nullptr);
    state_->Transition(commands, *texture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdCopyBufferToImage(commands, source.buffer, texture->image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    state_->submission.keep.push_back(std::move(buffer));
    state_->Touch(std::move(texture));
    return {};
}

Result<void> CommandBuffer::CopyTextureToBuffer(std::shared_ptr<Texture> texture, const TextureRegion& region,
                                                std::shared_ptr<Buffer> buffer, std::uint64_t offset,
                                                std::uint32_t bytes_per_row) {
    NIGHTCAP_TRY(copy, CopyRegion(*buffer, offset, bytes_per_row, *texture, region));
    if (Recorder* const tape = state_->recorder.get()) {
        tape->Call("copyFromTexture:toBuffer:", [texture = std::move(texture), region, buffer = std::move(buffer),
                                                 offset, bytes_per_row](CommandBuffer& to) {
            return to.CopyTextureToBuffer(texture, region, buffer, offset, bytes_per_row);
        });
        return {};
    }
    if (state_->LayoutOf(*texture) == VK_IMAGE_LAYOUT_UNDEFINED) return fail("the texture has no contents to copy");
    const State::Held held = state_->HoldDrawables();
    if (!held.live) return fail(kDrawableGone);
    const VkCommandBuffer commands = state_->submission.recording.commands;
    state_->Transition(commands, *texture, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    state_->OrderCopy(nullptr, buffer.get());
    state_->copies.Use(*buffer, true);
    state_->copies.Copied(nullptr, buffer.get());
    vkCmdCopyImageToBuffer(commands, texture->image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer->handle(), 1,
                           &copy);
    state_->submission.keep.push_back(std::move(buffer));
    state_->Touch(std::move(texture));
    return {};
}

Result<void> CommandBuffer::CopyBufferToBuffer(std::shared_ptr<Buffer> source, std::uint64_t source_offset,
                                               std::shared_ptr<Buffer> target, std::uint64_t target_offset,
                                               std::uint64_t size) {
    if (state_->committed || state_->in_pass) return fail("the command buffer cannot copy now");
    const auto fits = [size](const Buffer& buffer, std::uint64_t offset) {
        return offset <= buffer.length() && size <= buffer.length() - offset;
    };
    if (size == 0 || !fits(*source, source_offset) || !fits(*target, target_offset)) {
        return fail("the copy does not fit the buffers");
    }
    const std::uint64_t gap =
        source_offset > target_offset ? source_offset - target_offset : target_offset - source_offset;
    if (source == target && gap < size) return fail("the copy overlaps itself");
    if (Recorder* const tape = state_->recorder.get()) {
        tape->Call("copyFromBuffer:toBuffer:", [source = std::move(source), source_offset, target = std::move(target),
                                                target_offset, size](CommandBuffer& to) {
            return to.CopyBufferToBuffer(source, source_offset, target, target_offset, size);
        });
        return {};
    }
    const State::Held held = state_->HoldDrawables();
    if (!held.live) return fail(kDrawableGone);
    // The target first: a copy within one buffer then reads it on the GPU.
    const VkBuffer to = target->handle();
    NIGHTCAP_TRY(from, state_->uploads.Stage(state_->device, source, source_offset, size, 16, state_->submission.keep));
    const VkBufferCopy copy{from.offset, target_offset, size};
    state_->OrderCopy(source.get(), target.get());
    state_->copies.Use(*source, false);
    state_->copies.Use(*target, true);
    // A staged source is read from its snapshot, not itself.
    state_->copies.Copied(source->on_gpu() ? source.get() : nullptr, target.get());
    vkCmdCopyBuffer(state_->submission.recording.commands, from.buffer, to, 1, &copy);
    state_->submission.keep.push_back(std::move(source));
    state_->submission.keep.push_back(std::move(target));
    return {};
}

void CommandBuffer::PresentDrawable(std::shared_ptr<Layer::Drawable> drawable) {
    if (drawable == nullptr || state_->committed) return;
    if (Recorder* const tape = state_->recorder.get()) {
        tape->Present(std::move(drawable));
        return;
    }
    state_->presents.push_back(std::move(drawable));
}

void CommandBuffer::OnCompleted(std::function<void()> handler) {
    if (state_->committed) return;
    if (Recorder* const tape = state_->recorder.get()) {
        tape->Call("addCompletedHandler", [handler = std::move(handler)](CommandBuffer& to) {
            to.OnCompleted(handler);
            return Result<void>{};
        });
        return;
    }
    state_->submission.handlers.push_back(std::move(handler));
}

void CommandBuffer::OnCommit(std::shared_ptr<const CommitHook> hook) {
    if (state_->committed) return;
    if (Recorder* const tape = state_->recorder.get()) {
        tape->Call("commit hook", [hook = std::move(hook)](CommandBuffer& to) {
            to.OnCommit(hook);
            return Result<void>{};
        });
        return;
    }
    state_->commit_hook = std::move(hook);
}

Result<void> CommandBuffer::Commit() {
    if (state_->committed) return fail("the command buffer was already committed");
    if (Recorder* const tape = state_->recorder.get()) {
        tape_ = nullptr;
        state_->committed = true;
        state_->in_pass = false;
        state_->completion->Set(CommandStatus::kCommitted);
        tape->Commit();
        return {};
    }
    EncodeTotalsNow().Add(state_->counts);
    state_->counts = {};
    perf::TraceScope scope(perf::ActiveProfileTrace(), "commit command buffer", "metal");
    state_->uploads.Fill();
    scope.Arg("presents", static_cast<std::int64_t>(state_->presents.size()));
    CommandQueue::Shared& queue = *state_->queue;
    const graphics::VulkanDevice& vulkan = queue.device->vulkan();
    Submission& submission = state_->submission;
    const VkCommandBuffer commands = submission.recording.commands;

    // Held until the drawables are shown. A dead one is not shown.
    std::vector<std::shared_ptr<Layer::Drawable>>& presents = state_->presents;
    std::vector<const Texture*> shown;
    for (const auto& drawable : presents) shown.push_back(drawable->texture.get());
    State::Held held = state_->HoldDrawables(shown);
    std::erase_if(presents, [](const auto& drawable) { return !drawable->texture->IsLive(); });
    EndRenderPass();
    const bool runnable = held.live && !state_->broken;
    const std::shared_ptr<const CommitHook> hook = std::move(state_->commit_hook);
    if (hook != nullptr && runnable && hook->record) {
        FrameRecording recording(commands, state_.get());
        hook->record(recording);
    }

    std::vector<VkSemaphoreSubmitInfo> waits, signals;
    const auto semaphore = [](VkSemaphore which) {
        VkSemaphoreSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        info.semaphore = which;
        info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        return info;
    };
    // The first commands submitted that use a drawable's image wait until it
    // is acquired; the queue orders the rest after them.
    std::vector<Texture*> acquiring;
    const auto wait_for = [&](Texture& texture) {
        if (texture.acquire_wait() == VK_NULL_HANDLE || std::ranges::find(acquiring, &texture) != acquiring.end())
            return;
        acquiring.push_back(&texture);
        waits.push_back(semaphore(texture.acquire_wait()));
    };
    for (const auto& texture : state_->touched) wait_for(*texture);
    for (const std::shared_ptr<Layer::Drawable>& drawable : presents) {
        state_->Transition(commands, *drawable->texture, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        wait_for(*drawable->texture);
        signals.push_back(semaphore(drawable->frame.rendered));
    }

    if (runnable) gpu_timing::Write(commands, submission.recording.timing, gpu_timing::kBufferEnd);
    VkResult result = runnable ? vkEndCommandBuffer(commands) : VK_ERROR_SURFACE_LOST_KHR;
    if (result == VK_SUCCESS) {
        std::array<VkCommandBufferSubmitInfo, 4> buffers{};
        for (VkCommandBufferSubmitInfo& buffer : buffers) buffer.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        std::vector<VkImageMemoryBarrier2> fixes;
        std::vector<TwinUpload> twins;
        VkSubmitInfo2 submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        submit.waitSemaphoreInfoCount = static_cast<std::uint32_t>(waits.size());
        submit.pWaitSemaphoreInfos = waits.data();
        signals.push_back(semaphore(queue.timeline));
        submit.signalSemaphoreInfoCount = static_cast<std::uint32_t>(signals.size());
        submit.pSignalSemaphoreInfos = signals.data();
        const std::uint64_t submit_start = graphics::SteadyNowNs();
        {
            const std::lock_guard guard(queue.device->queue_lock());
            // Values must rise in submission order, so they are taken here.
            submission.value = signals.back().value = ++queue.last_value;
            Device& device = *queue.device;
            const std::uint64_t place = device.NextSubmit();
            const bool order = state_->copies.after > device.copies_ordered();
            // Buffers committed out of the order they were encoded in find images
            // elsewhere than their first barriers expect.
            for (const LayoutBook::Page& page : state_->layouts.pages()) {
                const VkImageLayout real = page.texture->submitted_layout();
                if (page.expects != real && page.expects != VK_IMAGE_LAYOUT_UNDEFINED) {
                    fixes.push_back(LayoutBarrier(*page.texture, real, page.expects));
                }
            }
            std::uint32_t count = 0;
            twins = device.twins().Take(submission.keep);
            if (!twins.empty()) {
                if (Result<VkCommandBuffer> uploads = queue.RecordAside(
                        submission.twins, [&](VkCommandBuffer aside) { RecordTwinUploads(aside, twins); })) {
                    buffers[count++].commandBuffer = *uploads;
                } else {
                    std::fprintf(stderr, "[metal] cannot update buffer twins: %s\n", uploads.error().message.c_str());
                    device.twins().GiveBack(twins);
                    twins.clear();
                }
            }
            if (order) buffers[count++].commandBuffer = queue.order_copies;
            if (!fixes.empty()) {
                if (Result<VkCommandBuffer> fixed = queue.RecordFixes(submission, fixes)) {
                    buffers[count++].commandBuffer = *fixed;
                } else {
                    std::fprintf(stderr, "[metal] cannot correct image layouts: %s\n", fixed.error().message.c_str());
                }
            }
            buffers[count++].commandBuffer = commands;
            submit.commandBufferInfoCount = count;
            submit.pCommandBufferInfos = buffers.data();
            result = vkQueueSubmit2(vulkan.queue(), 1, &submit, VK_NULL_HANDLE);
            if (result != VK_SUCCESS) device.twins().GiveBack(twins);
            if (result == VK_SUCCESS) {
                if (order) device.OrderCopiesBefore(place);
                state_->copies.Submitted(place);
                // Undefined only where the commands never moved the image: it stays put.
                for (const LayoutBook::Page& page : state_->layouts.pages()) {
                    if (page.leaves != VK_IMAGE_LAYOUT_UNDEFINED) page.texture->set_submitted_layout(page.leaves);
                }
            }
        }
        submission.submitted_ns = graphics::pacing::Now();
        graphics::DriverWaitTotals().submit_ns.fetch_add(graphics::SteadyNowNs() - submit_start,
                                                         std::memory_order_relaxed);
    }
    submission.submitted = result == VK_SUCCESS;
    if (submission.submitted) {
        for (Texture* texture : acquiring) {
            // Before the present below, the only way the image, and so the semaphore, comes back.
            if (texture->owner() != nullptr)
                texture->owner()->Waited(texture->acquire_wait(), queue.timeline, submission.value, state_->queue);
            texture->clear_acquire_wait();
        }
    } else {
        state_->copies.Submitted(0);
    }
    if (hook != nullptr && hook->submitted) hook->submitted(submission.submitted);
    if (!submission.submitted) {
        for (const LayoutBook::Page& page : state_->layouts.pages()) {
            page.texture->set_recorded_layout(page.texture->submitted_layout());
        }
    }
    for (const auto& texture : state_->touched) submission.keep.push_back(texture);
    state_->ForgetTouched();
    submission.completion->Set(submission.submitted ? CommandStatus::kScheduled : CommandStatus::kError);

    Result<void> outcome = submission.submitted ? Result<void>{} : VulkanFail("vkQueueSubmit2", result);
    const bool ends_frame = submission.submitted && !presents.empty();
    submission.presents = ends_frame;
    held.locks.clear();
    if (submission.submitted) {
        for (std::shared_ptr<Layer::Drawable>& drawable : presents) {
            if (Result<void> earlier = Layer::QueuePresent(std::move(drawable)); !earlier && outcome)
                outcome = std::move(earlier);
        }
    }
    presents.clear();
    state_->bindings.reset();
    state_->render = {};
    state_->committed = true;
    submission.trace = state_->trace.Flush(state_->id);
    {
        const std::lock_guard guard(queue.lock);
        queue.pending.push_back(std::move(submission));
    }
    queue.wake.notify_one();
    if (ends_frame && !state_->replayed) graphics::pacing::EndFrame();
    if (ends_frame) CountTracedFrame();
    return outcome;
}

void CommandBuffer::WaitUntilCompleted() {
    if (!state_->committed) return;
    perf::TraceScope scope(perf::ActiveProfileTrace(), "wait until completed", "metal");
    const graphics::pacing::Timed timed(graphics::pacing::Wait::kGpuWait);
    Completion& completion = *state_->completion;
    std::unique_lock guard(completion.lock);
    completion.changed.wait(guard, [&] { return completion.finished; });
}

void CommandBuffer::WaitUntilScheduled() {
    if (!state_->committed) return;
    Completion& completion = *state_->completion;
    std::unique_lock guard(completion.lock);
    completion.changed.wait(guard,
                            [&] { return completion.finished || completion.status != CommandStatus::kCommitted; });
}

CommandStatus CommandBuffer::status() const {
    Completion& completion = *state_->completion;
    const std::lock_guard guard(completion.lock);
    return completion.status;
}

Result<std::shared_ptr<CommandQueue>> CommandQueue::Create(std::shared_ptr<Device> device, bool encode_on_worker) {
    std::shared_ptr<CommandQueue> out(new CommandQueue());
    out->shared_ = std::make_shared<Shared>();
    out->shared_->device = std::move(device);
    out->shared_->on_worker = encode_on_worker;
    out->shared_->cache = std::make_unique<DescriptorCache>(out->shared_->device);
    VkSemaphoreTypeCreateInfo type{};
    type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo timeline{};
    timeline.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    timeline.pNext = &type;
    if (const VkResult result =
            vkCreateSemaphore(out->shared_->device->vulkan().device(), &timeline, nullptr, &out->shared_->timeline);
        result != VK_SUCCESS) {
        return VulkanFail("vkCreateSemaphore", result);
    }
    NIGHTCAP_TRY_VOID(out->shared_->RecordOrderCopies());
    // The thread keeps the state alive, so it can outlive this object when
    // the last reference goes from inside a completion handler.
    out->shared_->worker = std::thread([shared = out->shared_] { shared->Run(); });
    Shared::Register(out->shared_);
    return out;
}

CommandQueue::~CommandQueue() {
    if (shared_->on_worker) DrainEncodeThread();
    shared_->Stop();
}

Result<std::unique_ptr<CommandBuffer>> CommandQueue::MakeCommandBuffer() {
    const perf::TraceScope zone(perf::ActiveProfileTrace(), "make command buffer", "metal");
    NIGHTCAP_TRY(recording, shared_->Take());
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (const VkResult result = vkBeginCommandBuffer(recording.commands, &begin); result != VK_SUCCESS) {
        shared_->Recycle(std::move(recording));
        return VulkanFail("vkBeginCommandBuffer", result);
    }
    gpu_timing::Begin(recording.commands, recording.timing);
    auto state = std::make_unique<CommandBuffer::State>();
    state->queue = shared_;
    state->device = shared_->device;
    state->copies.device = state->device.get();
    state->cache = shared_->cache.get();
    static std::atomic<std::uint64_t> next_id{1};
    state->id = next_id.fetch_add(1, std::memory_order_relaxed);
    state->submission.recording = std::move(recording);
    state->completion = std::make_shared<Completion>();
    state->submission.completion = state->completion;
    if (!shared_->on_worker) return std::unique_ptr<CommandBuffer>(new CommandBuffer(std::move(state)));
    state->replayed = true;
    auto front = std::make_unique<CommandBuffer::State>();
    front->queue = shared_;
    front->device = shared_->device;
    front->id = state->id;
    front->completion = state->completion;
    front->bindings.reset();
    front->pass_state.reset();
    front->emitted_state.reset();
    front->recorder = std::make_unique<Recorder>(std::unique_ptr<CommandBuffer>(new CommandBuffer(std::move(state))));
    return std::unique_ptr<CommandBuffer>(new CommandBuffer(std::move(front)));
}

}  // namespace nightcap::metal
