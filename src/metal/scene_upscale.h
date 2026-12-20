// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_SRC_METAL_SCENE_UPSCALE_H_
#define NIGHTCAP_SRC_METAL_SCENE_UPSCALE_H_

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "nightcap/base/result.h"
#include "nightcap/metal/resources.h"
#include "nightcap/metal/upscale.h"
#include "nightcap/upscale/camera.h"

namespace nightcap::upscale {
class Upscaler;
class Sharpener;
class Smaa;
class FgDepthResolver;
}

namespace nightcap::metal {

class Device;
class Function;
class RenderPipeline;
class Texture;
struct StageBindings;

// Why a pass's draws gave no camera; `why` points at a string literal.
struct CameraMiss {
    const char* why = nullptr;
    std::uint64_t offset = 0;
    std::uint64_t length = 0;
    // The pass's first draw: its vertex function and what slot 0 held.
    bool first_seen = false;
    std::shared_ptr<Function> first_function;
    std::uint64_t first_length = 0;
    bool first_private = false;
};

std::optional<upscale::Camera> ReadCamera(const RenderPipeline& pipeline, const StageBindings& vertex,
                                          CameraMiss& miss);

// Counts frames that showed the scaled 3D world without the upscaler. A
// screen that sampled no render target as large as the 3D pass, such as a
// loading screen drawn over it, covers the world and does not count.
class TakeoverWatch {
public:
    // A few seconds of play before the scale goes back to 100%, so a slow
    // first frame does not end it.
    static constexpr std::uint32_t kGiveUpAfter = 600;
    void SceneDrawn(VkExtent2D drawn) {
        drawn_.store((std::uint64_t{drawn.width} << 32) | drawn.height, std::memory_order_relaxed);
    }
    bool FrameShown(VkExtent2D largest_target) {
        if (ever_upscaled_.load(std::memory_order_relaxed)) {
            drawn_.store(0, std::memory_order_relaxed);
            return false;
        }
        const std::uint64_t drawn = drawn_.exchange(0, std::memory_order_relaxed);
        if (drawn == 0 || largest_target.width < (drawn >> 32) || largest_target.height < (drawn & 0xFFFFFFFFU)) {
            return false;
        }
        return missed_.fetch_add(1, std::memory_order_relaxed) + 1 == kGiveUpAfter;
    }
    // The frame's 3D pass was shown by the upscaler, so it is not counted.
    void Upscaled() {
        ever_upscaled_.store(true, std::memory_order_relaxed);
        drawn_.store(0, std::memory_order_relaxed);
        missed_.store(0, std::memory_order_relaxed);
    }

private:
    std::atomic<bool> ever_upscaled_{false};
    std::atomic<std::uint64_t> drawn_{0};
    std::atomic<std::uint32_t> missed_{0};
};

// What a screen draw must sample to be the scene's: a texture the scene
// was drawn to, or one the scene's target size. Pointers are only compared.
struct SceneMatch {
    bool any = false;
    VkExtent2D area{};
    std::array<const Texture*, 4> textures{};
    bool Fits(const Texture* texture) const;
};

struct SceneJitter {
    std::array<float, 2> offset{};
    // FSR 2's log2(render / display) - 1: -1.58 at 67%.
    float mip_bias = 0.0F;
};

struct PassScene {
    std::shared_ptr<Texture> color;
    std::shared_ptr<Texture> depth;
    VkExtent2D area{};
    // The largest viewport its draws used; the client's render scale draws
    // the scene into the top-left corner of full-size targets.
    VkExtent2D drawn{};
    std::optional<upscale::Camera> camera;
    CameraMiss camera_miss;
    std::uint32_t draws = 0;
    // A screen pass: whether the upscaler replaced one of its draws, and the size
    // of the first texture a draw sampled, for the log when none matched.
    bool upscaled = false;
    VkExtent2D first_sampled{};
    // The largest render target its draws sampled; loading images are not ones.
    VkExtent2D largest_target{};
    // Render pixels added to its render-scaled viewports' origin.
    std::optional<std::array<float, 2>> jitter;
    float mip_bias = 0.0F;
    std::optional<SceneMatch> match;
    // The 3D pass: whether the reactive mask's solid-only copy was taken, at
    // which draw see-through ones began, and how many depth-writing draws
    // came after that point (drawn into the mask too).
    static constexpr std::uint32_t kNoDraw = UINT32_MAX;
    bool opaque_taken = false;
    std::uint32_t see_through_at = kNoDraw;
    std::uint32_t solid_after = 0;
    // Nightcap-FG v2: staged pure-3D capture metadata for the current screen pass.
    std::shared_ptr<Texture> fg_depth;
    std::optional<upscale::Reprojection> fg_reproj;
    std::size_t fg_slot = 0;
};

class SceneUpscaler final {
public:
    struct Scene {
        std::shared_ptr<Texture> depth;
        VkExtent2D extent{};
        VkExtent2D area{};
        upscale::Camera camera;
        // Opaque() holds the scene before its see-through draws.
        bool opaque = false;
        std::weak_ptr<Texture> color;
    };

    explicit SceneUpscaler(Device& device);
    ~SceneUpscaler();
    SceneUpscaler(const SceneUpscaler&) = delete;
    SceneUpscaler& operator=(const SceneUpscaler&) = delete;

    void PassEnded(const PassScene& pass);
    std::optional<VkExtent2D> Drawn(const Texture& texture);
    std::optional<Scene> SceneOf(VkExtent2D extent);
    // The scene drawn into a target of this size.
    std::optional<Scene> SceneSized(VkExtent2D area);
    SceneMatch Candidates();
    // Whether a full-size pass of `area` into `color` can be this frame's 3D
    // scene: the window's size, and the target of the frame's first such pass
    // with a camera. Icons and ViewportFrames draw 3D into targets of their own.
    bool WholeScene(VkExtent2D area, const Texture& color);
    // With the lock held. The upscaler showed the scene: a later frame needs its own.
    void Used(VkExtent2D render, VkExtent2D display, VkExtent2D area, const std::shared_ptr<Texture>& screen);
    void NoteShownImage(bool own);
    // With the lock held. SA-RCAS alone showed the scene.
    void Sharpened(const std::shared_ptr<Texture>& screen);
    std::optional<SceneJitter> PassJitter(VkExtent2D area);
    // With the lock held. The image the client's own draw reads the upscaler's
    // result from, kept while its format and size stay the same.
    Result<std::shared_ptr<Texture>> Shown(const std::shared_ptr<Device>& device, const TextureDescriptor& scene,
                                           VkExtent2D size);
    // With the lock held. The reactive mask's copy of the scene before its
    // see-through draws, kept like Shown's.
    Result<std::shared_ptr<Texture>> Opaque(const std::shared_ptr<Device>& device, const TextureDescriptor& scene,
                                            VkExtent2D size);
    const std::shared_ptr<Texture>& opaque() const { return opaque_; }
    // With the lock held. Counts this frame's copies for the reactive mask: false
    // for one a later copy will replace, as the last frame's last copy did.
    bool TakesOpaque();
    // What the last frame showed of its 3D pass, for the log.
    std::string Describe();
    void Swapped() { takeover_.Upscaled(); }

    // With the lock held. Null once the upscaler failed to start.
    upscale::Upscaler* Upscaler();
    // With the lock held. SA-RCAS without an upscaler; null once it failed to start.
    upscale::Sharpener* SceneSharpener();
    // With the lock held. Null once SMAA failed to start.
    upscale::Smaa* SceneSmoother();
    // With the lock held. SMAA's result before it is sharpened, kept like Shown's.
    Result<std::shared_ptr<Texture>> Smoothed(const std::shared_ptr<Device>& device, const TextureDescriptor& scene,
                                              VkExtent2D size);
    // Nightcap-FG v2 4-slot ring for real 3D depth and pure-3D scene snapshots.
    static constexpr std::size_t kFgRing = 4;
    std::size_t NextFgSlot() { return fg_ring_idx_++ % kFgRing; }
    upscale::FgDepthResolver* FgDepthResolver();
    Result<std::shared_ptr<Texture>> FgDepth(const std::shared_ptr<Device>& device, std::size_t slot, VkExtent2D size);
    Result<std::shared_ptr<Texture>> FgPure3d(const std::shared_ptr<Device>& device, std::size_t slot,
                                              const TextureDescriptor& drawable_desc, VkExtent2D size);
    upscale::CameraHistory& history() { return history_; }
    std::mutex& lock() { return lock_; }

private:
    struct DrawnPart {
        std::weak_ptr<Texture> texture;
        VkExtent2D extent{};
    };

    Device& device_;
    std::mutex lock_;
    std::array<DrawnPart, 4> drawn_{};
    std::size_t next_drawn_ = 0;
    // Without its depth, which is held weakly: a texture keeps its Device alive.
    std::optional<Scene> scene_;
    std::weak_ptr<Texture> scene_depth_;
    VkExtent2D screen_area_{};
    std::weak_ptr<Texture> frame_scene_;
    int shows_own_image_ = -1;
    std::optional<Scene> WithDepth() const;
    struct PassNote {
        VkExtent2D area{};
        VkExtent2D drawn{};
        VkExtent2D first_sampled{};
        std::uint32_t draws = 0;
        bool depth = false;
        bool screen = false;
        bool camera = false;
        bool upscaled = false;
        CameraMiss miss;
        // Only compared within the frame, never followed.
        const Texture* target = nullptr;
    };
    void NotePass(const PassScene& pass);
    static constexpr std::size_t kPassesNoted = 64;
    static constexpr int kDumps = 6;
    std::vector<PassNote> frame_passes_;
    int last_shown_ = -1;
    int dumps_ = 0;
    VkExtent2D cameraless_{};
    CameraMiss camera_miss_;
    TakeoverWatch takeover_;
    std::atomic<bool> engaged_{false};
    // The drawable the upscaler last drew to. Weak: a new drawable can reuse a
    // freed one's address.
    std::weak_ptr<Texture> shown_on_;
    // Below this the offsets would round to whole pixels (Vulkan's minimum is 0).
    static constexpr int kJitterSubPixelBits = 4;
    int sub_pixel_bits_ = -1;
    std::uint32_t jitter_index_ = 0;
    std::uint32_t jitter_phases_ = 0;
    float mip_bias_ = 0.0F;
    VkExtent2D jitter_area_{};
    // Held strongly, so the Device is kept until exit while the upscaler has run.
    std::shared_ptr<Texture> shown_;
    std::shared_ptr<Texture> opaque_;
    std::uint32_t opaque_copies_ = 0;
    std::uint32_t last_opaque_copies_ = 0;
    bool logged_skip_ = false;
    int order_logs_ = 0;
    std::uint64_t solid_after_passes_ = 0;
    upscale::CameraHistory history_;
    std::unique_ptr<upscale::Upscaler> upscaler_;
    bool failed_ = false;
    std::unique_ptr<upscale::Sharpener> sharpener_;
    bool sharpener_failed_ = false;
    std::unique_ptr<upscale::Smaa> smaa_;
    std::shared_ptr<Texture> smoothed_;
    bool smaa_failed_ = false;
    std::array<std::shared_ptr<Texture>, kFgRing> fg_depth_ring_{};
    std::array<std::shared_ptr<Texture>, kFgRing> fg_pure3d_ring_{};
    std::size_t fg_ring_idx_ = 0;
    std::unique_ptr<upscale::FgDepthResolver> fg_depth_resolver_;
    bool fg_depth_failed_ = false;
};

}

#endif
