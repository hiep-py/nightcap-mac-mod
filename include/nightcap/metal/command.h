// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_METAL_COMMAND_H_
#define NIGHTCAP_METAL_COMMAND_H_

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "nightcap/base/result.h"
#include "nightcap/metal/device.h"
#include "nightcap/metal/layer.h"
#include "nightcap/metal/pipeline.h"
#include "nightcap/metal/resources.h"

namespace nightcap::metal {

enum class LoadAction : std::uint64_t { kDontCare = 0, kLoad = 1, kClear = 2 };
enum class StoreAction : std::uint64_t {
    kDontCare = 0,
    kStore = 1,
    kMultisampleResolve = 2,
    kStoreAndMultisampleResolve = 3,
};

enum class CommandStatus : std::uint64_t {
    kNotEnqueued = 0,
    kEnqueued = 1,
    kCommitted = 2,
    kScheduled = 3,
    kCompleted = 4,
    kError = 5,
};

struct Attachment {
    std::shared_ptr<Texture> texture;
    std::shared_ptr<Texture> resolve_texture;
    std::uint32_t level = 0;
    std::uint32_t slice = 0;
    LoadAction load = LoadAction::kDontCare;
    StoreAction store = StoreAction::kDontCare;
    // Colour as RGBA; a depth attachment uses [0], a stencil one `clear_stencil`.
    std::array<double, 4> clear{};
    std::uint32_t clear_stencil = 0;
};

inline constexpr std::size_t kMaxColorAttachments = 8;

struct RenderPass {
    std::array<Attachment, kMaxColorAttachments> colors;
    Attachment depth;
    Attachment stencil;
};

// Part of one level of one slice. A 3D texture's planes are origin.z on.
struct TextureRegion {
    std::uint32_t level = 0;
    std::uint32_t slice = 0;
    VkOffset3D origin{};
    VkExtent3D size{};
};

// MTLViewport: the origin is the top left.
struct Viewport {
    double x = 0.0;
    double y = 0.0;
    double width = 0.0;
    double height = 0.0;
    double near = 0.0;
    double far = 1.0;
};

class CommandQueue;
class Recorder;

// Commands a commit hook adds to its buffer, recorded just before it is submitted.
class FrameRecording {
public:
    VkCommandBuffer commands() const { return commands_; }
    // Moves `texture` to `layout`; the buffer keeps it until its work is done.
    void Use(const std::shared_ptr<Texture>& texture, VkImageLayout layout);

private:
    friend class CommandBuffer;
    FrameRecording(VkCommandBuffer commands, void* state) : commands_(commands), state_(state) {}
    VkCommandBuffer commands_;
    void* state_;
};

// `submitted` runs after the submit, false when it failed or nothing ran.
struct CommitHook {
    std::function<void(FrameRecording&)> record;
    std::function<void(bool submitted)> submitted;
};

template <class T>
using Lookup = const std::shared_ptr<T>& (*)(void* handle, std::shared_ptr<T>& keep);

struct HandleHooks {
    void (*retain)(void* handle) = nullptr;
    void (*release)(void* handle) = nullptr;
};
void SetHandleHooks(HandleHooks hooks);

// One MTLCommandBuffer. Encoding is single-threaded, as in Metal; different
// command buffers may be encoded on different threads.
class CommandBuffer final {
public:
    // Not committed: what was encoded is dropped.
    ~CommandBuffer();

    CommandBuffer(const CommandBuffer&) = delete;
    CommandBuffer& operator=(const CommandBuffer&) = delete;

    // Fails for a pass with no attachment, or one Vulkan cannot render to.
    Result<void> BeginRenderPass(const RenderPass& pass);
    void EndRenderPass();

    // The blit encoder's copies, outside a render pass. `bytes_per_row` is
    // the buffer's row pitch; 0 packs rows tightly. Fails for a region or a
    // buffer range that does not fit.
    Result<void> CopyBufferToTexture(std::shared_ptr<Buffer> buffer, std::uint64_t offset, std::uint32_t bytes_per_row,
                                     std::shared_ptr<Texture> texture, const TextureRegion& region);
    Result<void> CopyTextureToBuffer(std::shared_ptr<Texture> texture, const TextureRegion& region,
                                     std::shared_ptr<Buffer> buffer, std::uint64_t offset, std::uint32_t bytes_per_row);
    // Fails for an empty range, one outside either buffer, or one that
    // overlaps itself.
    Result<void> CopyBufferToBuffer(std::shared_ptr<Buffer> source, std::uint64_t source_offset,
                                    std::shared_ptr<Buffer> target, std::uint64_t target_offset, std::uint64_t size);

    // `target` names where the region's origin lands; its size is unused.
    // Fails unless both textures hold texels of one size and sample count.
    Result<void> CopyTextureToTexture(std::shared_ptr<Texture> source, const TextureRegion& region,
                                      std::shared_ptr<Texture> target, const TextureRegion& target_origin);
    // A texture with no contents yet is left as it is.
    Result<void> GenerateMipmaps(std::shared_ptr<Texture> texture);

    // A render pass starts with nothing bound; a slot Metal lacks is ignored.
    void SetBuffer(air::Stage stage, std::uint64_t slot, const std::shared_ptr<Buffer>& buffer, std::uint64_t offset);
    void SetBufferOffset(air::Stage stage, std::uint64_t slot, std::uint64_t offset);
    void SetTexture(air::Stage stage, std::uint64_t slot, const std::shared_ptr<Texture>& texture);
    void SetSampler(air::Stage stage, std::uint64_t slot, const std::shared_ptr<Sampler>& sampler);
    void SetBuffer(air::Stage stage, std::uint64_t slot, void* handle, Lookup<Buffer> lookup, std::uint64_t offset);
    void SetTexture(air::Stage stage, std::uint64_t slot, void* handle, Lookup<Texture> lookup);
    void SetSampler(air::Stage stage, std::uint64_t slot, void* handle, Lookup<Sampler> lookup);
    void ResetKernelBindings();

    void SetRenderPipeline(const std::shared_ptr<RenderPipeline>& pipeline);
    void SetDepthStencil(std::shared_ptr<const DepthStencil> state);
    void SetRenderPipeline(void* handle, Lookup<RenderPipeline> lookup);
    void SetDepthStencil(void* handle, Lookup<const DepthStencil> lookup);
    void SetViewport(const Viewport& viewport);
    void SetScissor(std::uint64_t x, std::uint64_t y, std::uint64_t width, std::uint64_t height);
    // MTLCullMode and MTLWinding.
    void SetCullMode(std::uint64_t mode);
    void SetFrontFacing(std::uint64_t winding);
    void SetDepthBias(float bias, float slope_scale, float clamp);
    void SetDepthClamp(bool clamp);
    void SetWireframe(bool wireframe);
    void SetStencilReference(std::uint32_t reference);

    // Inside a render pass with a pipeline set. Fail when a slot the
    // pipeline's functions read has nothing bound, and draw nothing then.
    Result<void> Draw(Primitive primitive, std::uint32_t first, std::uint32_t count, std::uint32_t instances,
                      std::uint32_t base_instance);
    // `wide` indices are 32 bits, the others 16.
    Result<void> DrawIndexed(Primitive primitive, std::uint32_t count, bool wide,
                             const std::shared_ptr<Buffer>& indices, std::uint64_t offset, std::uint32_t instances,
                             std::int32_t base_vertex, std::uint32_t base_instance);
    Result<void> DrawIndexed(Primitive primitive, std::uint32_t count, bool wide, void* indices, Lookup<Buffer> lookup,
                             std::uint64_t offset, std::uint32_t instances, std::int32_t base_vertex,
                             std::uint32_t base_instance);
    Result<void> Dispatch(std::shared_ptr<ComputePipeline> pipeline, const std::array<std::uint32_t, 3>& groups,
                          const std::array<std::uint32_t, 3>& threads_per_group);

    void PresentDrawable(std::shared_ptr<Layer::Drawable> drawable);
    void OnCompleted(std::function<void()> handler);
    // Runs at Commit; a later call replaces it.
    void OnCommit(std::shared_ptr<const CommitHook> hook);

    // Once only. The buffer's work continues after this object is destroyed.
    Result<void> Commit();
    // Returns at once for a buffer that was never committed.
    void WaitUntilCompleted();
    void WaitUntilScheduled();
    CommandStatus status() const;

private:
    friend class CommandQueue;
    friend class FrameRecording;
    struct State;
    explicit CommandBuffer(std::unique_ptr<State> state);
    Result<VkBufferImageCopy> CopyRegion(const Buffer& buffer, std::uint64_t offset, std::uint32_t bytes_per_row,
                                         const Texture& texture, const TextureRegion& region) const;
    // `again` re-sends a draw's state without counting the draw twice.
    Result<VkCommandBuffer> PrepareDraw(Primitive primitive, bool again = false);
    // After PrepareDraw: the scene texture swapped out for the upscaler's result, to
    // put back after the draw, or null. Sends the draw's state again whenever
    // it stopped rendering, the swap failed or not.
    Result<std::shared_ptr<Texture>> UpscaleScene(VkCommandBuffer commands, Primitive primitive);
    // After the upscaled 3D scene draw onto the drawable: copies the pure 3D frame (0% UI)
    // and publishes the full Nightcap-FG v2 scene packet (camera + depth + pure3d).
    Result<void> CapturePure3dScene(VkCommandBuffer commands);
    // Before PrepareDraw: copies the 3D scene for the upscaler's reactive mask at its
    // first see-through draw.
    Result<void> CaptureSolidScene();

    std::unique_ptr<State> state_;
    // A recording buffer's tape until commit or drop, read first by every
    // setter; null in a buffer that encodes directly.
    Recorder* tape_ = nullptr;
};

class CommandQueue final {
public:
    static Result<std::shared_ptr<CommandQueue>> Create(std::shared_ptr<Device> device, bool encode_on_worker = false);
    ~CommandQueue();

    CommandQueue(const CommandQueue&) = delete;
    CommandQueue& operator=(const CommandQueue&) = delete;

    Result<std::unique_ptr<CommandBuffer>> MakeCommandBuffer();

private:
    friend class CommandBuffer;
    struct Shared;
    CommandQueue() = default;

    std::shared_ptr<Shared> shared_;
};

}

#endif
