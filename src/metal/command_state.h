// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_SRC_METAL_COMMAND_STATE_H_
#define NIGHTCAP_SRC_METAL_COMMAND_STATE_H_

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <vector>

#include "bindings.h"
#include "copy_order.h"
#include "nightcap/metal/command.h"
#include "pass_trace.h"
#include "recorder.h"
#include "scene_upscale.h"
#include "layout_book.h"
#include "upload_staging.h"

namespace nightcap::metal {

std::atomic<std::uint64_t>& DrawCounter();

// A pool of its own for each buffer: a VkCommandPool takes one thread at a
// time, and Metal lets each buffer be encoded on a different one.
struct Recording {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkQueryPool timing = VK_NULL_HANDLE;  // see gpu_timing.h
};

struct Completion {
    std::mutex lock;
    std::condition_variable changed;
    CommandStatus status = CommandStatus::kNotEnqueued;
    // After the handlers: they read the final status, and a waiter must not
    // return before they ran.
    bool finished = false;

    void Set(CommandStatus value) {
        {
            const std::lock_guard guard(lock);
            status = value;
        }
        changed.notify_all();
    }
    void Finish() {
        {
            const std::lock_guard guard(lock);
            finished = true;
        }
        changed.notify_all();
    }
};

struct Submission {
    Recording recording;
    // Run first: barriers to the layouts `recording` expects. Usually empty.
    Recording fixup;
    // Run before that: managed buffers' writes copied into their twins.
    Recording twins;
    std::shared_ptr<Completion> completion;
    std::vector<std::function<void()>> handlers;
    // What the commands use, alive until the GPU is done with it.
    std::vector<std::shared_ptr<const void>> keep;
    std::uint64_t submitted_ns = 0;
    // What the queue's timeline reaches when the commands are done.
    std::uint64_t value = 0;
    bool submitted = false;
    bool presents = false;
    // The upscale's timestamps are one pair per buffer: only the first is timed.
    bool upscale_timed = false;
    // A traced buffer's lines, printed with their GPU times after the fence.
    std::unique_ptr<TimedTrace> trace;
};

struct PassState {
    std::array<VkRenderingAttachmentInfo, kMaxColorAttachments> colors{};
    VkRenderingAttachmentInfo depth{};
    VkRenderingAttachmentInfo stencil{};
    std::array<VkFormat, kMaxColorAttachments> formats{};
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkFormat stencil_format = VK_FORMAT_UNDEFINED;
    std::uint32_t color_count = 0;
    bool has_depth = false;
    bool has_stencil = false;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkExtent2D area{};
    // The area in the client's units, larger than `area` when the targets are scaled.
    VkExtent2D asked{};
    std::vector<const Texture*> targets;
    bool rendering = false;
    bool skip_pass = false;
    TextureReads reads;
};

inline constexpr std::uint32_t kDirtyViewport = 1;
inline constexpr std::uint32_t kDirtyScissor = 2;
inline constexpr std::uint32_t kDirtyRaster = 4;
inline constexpr std::uint32_t kDirtyDepthStencil = 8;
inline constexpr std::uint32_t kDirtyStencilReference = 16;
inline constexpr std::uint32_t kDirtyVertexBuffers = 32;
inline constexpr std::uint32_t kDirtyOffsets = 64;
// Shifted left by the air::SlotKind whose descriptor set is stale.
inline constexpr std::uint32_t kDirtySets = 128;
inline constexpr std::uint32_t kDirtyEverything = 0x3FF;

struct EmittedState {
    std::optional<VkViewport> viewport;
    std::optional<VkRect2D> scissor;
    std::optional<std::uint32_t> cull, front_face, bias_enable, depth_test, depth_write, depth_compare, stencil_test,
        stencil_reference;
    std::optional<std::array<float, 3>> bias;
    std::array<std::optional<std::array<std::uint32_t, 6>>, 2> stencil;
    std::array<std::optional<std::array<std::uint64_t, 2>>, kBufferSlots> vertex;
    std::optional<std::array<std::uint64_t, 3>> index;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::optional<Primitive> topology;
    bool blend_constants = false;
    BoundSets sets;
};

struct RenderState {
    std::shared_ptr<RenderPipeline> pipeline;
    // What the last push gave shaders that read their position.
    std::array<float, 2> position_scale{1.0F, 1.0F};
    std::uint32_t scaled_textures = 0;
    std::array<float, 2> texture_scale{1.0F, 1.0F};
    std::shared_ptr<const DepthStencil> depth_stencil;
    Viewport viewport;
    VkRect2D scissor{};
    std::uint64_t cull = 0;
    std::uint64_t winding = 0;
    float depth_bias = 0.0F;
    float slope_scale = 0.0F;
    float bias_clamp = 0.0F;
    bool depth_clamp = false;
    bool wireframe = false;
    std::uint32_t stencil_reference = 0;
    VkPipeline made = VK_NULL_HANDLE;
    RenderVariant made_variant;
    std::uint32_t dirty = kDirtyEverything;
};

inline constexpr const char* kDrawableGone = "a drawable the commands draw to has lost its image";

// A barrier into `layout` from where the commands `layouts` describes leave the image so far.
void Transition(LayoutBook& layouts, VkCommandBuffer commands, Texture& texture, VkImageLayout layout);

// Orders what was written before against what reads it next. Vulkan runs a
// command buffer's commands in order only where it is told they depend.
void Barrier(VkCommandBuffer commands, VkPipelineStageFlags2 from, VkPipelineStageFlags2 to);
// Fails for a drawable's texture, or a region that is not inside a level.
Result<VkExtent3D> RegionFits(const Texture& texture, const TextureRegion& region);

struct CommandBuffer::State {
    std::shared_ptr<CommandQueue::Shared> queue;
    std::shared_ptr<Device> device;
    DescriptorCache* cache = nullptr;
    std::uint64_t id = 0;
    Submission submission;
    std::shared_ptr<Completion> completion;
    std::vector<std::shared_ptr<Layer::Drawable>> presents;
    std::shared_ptr<const CommitHook> commit_hook;
    std::vector<std::shared_ptr<Texture>> touched;
    std::vector<const Texture*> drawn;
    bool in_pass = false;
    bool committed = false;
    // A pass's draws could not be recorded: the commands cannot run.
    bool broken = false;
    // Null in a recorder's front buffer, which only records: the client's
    // upload threads leak those, so they stay small.
    std::unique_ptr<PassState> pass_state = std::make_unique<PassState>();
    RenderState render;
    std::unique_ptr<EmittedState> emitted_state = std::make_unique<EmittedState>();
    std::unique_ptr<Bindings> bindings = std::make_unique<Bindings>();
    EncodeCounts counts;
    std::unique_ptr<Recorder> recorder;
    bool replayed = false;
    UploadStaging uploads;
    LayoutBook layouts;

    void Transition(VkCommandBuffer commands, Texture& texture, VkImageLayout layout) {
        metal::Transition(layouts, commands, texture, layout);
    }
    VkImageLayout LayoutOf(Texture& texture) { return layouts.Of(texture).leaves; }
    // Metal runs a buffer's blits in order; Vulkan overlaps copies it is not
    // told depend. The buffers copies read and wrote since the last barrier.
    std::vector<const Buffer*> copy_reads, copy_writes;

    // Before a copy: a barrier only if it would race one since the last.
    void OrderCopy(const Buffer* reads, const Buffer* writes);
    // Before anything else that may read what copies wrote; free when none did.
    void FlushCopies();
    CopyOrder copies;
    PassTrace trace;
    PassScene scene;

    Result<void> BeginRendering();
    void StopRendering();

    void Touch(std::shared_ptr<Texture> texture) {
        if (texture->owner() != nullptr && std::ranges::find(drawn, texture.get()) == drawn.end()) {
            drawn.push_back(texture.get());
        }
        touched.push_back(std::move(texture));
    }
    void ForgetTouched() {
        layouts.Clear();
        touched.clear();
        drawn.clear();
    }

    struct Held {
        std::vector<std::unique_lock<std::recursive_mutex>> locks;
        // False once a drawable the commands drew to has lost its image.
        // Nothing more may be recorded then, and the commands cannot run.
        bool live = true;
    };
    // A resize or a closed window can take a drawable's image at any time,
    // so the owners of those drawn to, and of `more`, are held while the
    // caller records or submits: in one order for every thread.
    Held HoldDrawables(const std::vector<const Texture*>& more = {}) const {
        std::vector<ImageOwner*> owners;
        owners.reserve(drawn.size() + more.size());
        for (const Texture* texture : drawn) owners.push_back(texture->owner());
        for (const Texture* texture : more) {
            if (texture->owner() != nullptr) owners.push_back(texture->owner());
        }
        std::sort(owners.begin(), owners.end());
        owners.erase(std::unique(owners.begin(), owners.end()), owners.end());
        Held held;
        for (ImageOwner* owner : owners) held.locks.push_back(owner->Hold());
        held.live = std::all_of(drawn.begin(), drawn.end(), [](const Texture* texture) { return texture->IsLive(); });
        return held;
    }
};

}

#endif
