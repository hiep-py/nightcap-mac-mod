// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "scene_upscale.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <utility>

#include "command_state.h"
#include "gpu_timing.h"
#include "hd530_mods.h"
#include "nightcap/graphics/vulkan_present_mode.h"
#include "nightcap/metal/upscale.h"
#include "nightcap/upscale/framegen.h"
#include "nightcap/upscale/smaa.h"
#include "nightcap/upscale/upscaler.h"

namespace nightcap::metal {

namespace {

std::atomic<bool> g_on{false};
std::atomic<bool> g_native{false};
std::atomic<upscale::UpscalerKind> g_kind{upscale::UpscalerKind::kSgsr2};
std::atomic<float> g_sharpness{0.0F};
std::atomic<bool> g_smaa{false};
std::mutex g_give_up_lock;
std::function<void()> g_give_up;
std::mutex g_skipped_lock;
std::string g_skipped;

// The client's per-frame shader constants ("Globals"): its vertex shaders
// take them at buffer 0, a block whose first matrix is the camera's
// view-projection, with the camera's position at byte 176. It was 976 bytes
// until 0.750 appended a field (992); new fields go at the end.
constexpr std::uint32_t kGlobalsSize = 976;
constexpr std::size_t kCameraPositionAt = 176;

bool Smaller(VkExtent2D part, VkExtent2D whole) {
    return part.width > 0 && part.height > 0 && part.width <= whole.width && part.height <= whole.height &&
           (part.width < whole.width || part.height < whole.height);
}

bool Same(VkExtent2D a, VkExtent2D b) { return a.width == b.width && a.height == b.height; }

using DrawShown = std::function<Result<void>(const upscale::DrawTarget&, const VkViewport&, const VkRect2D&)>;

Result<void> ShowIn(LayoutBook& layouts, VkCommandBuffer commands, Texture& shown, VkExtent2D display,
                    const DrawShown& draw) {
    Transition(layouts, commands, shown, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderingAttachmentInfo color{};
    color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color.imageView = shown.view();
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea = {{0, 0}, display};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;
    vkCmdBeginRendering(commands, &rendering);
    upscale::DrawTarget target;
    target.colors[0] = shown.format().format;
    target.color_count = 1;
    target.sharpness = g_sharpness.load(std::memory_order_relaxed);
    const VkViewport viewport{0.0F, 0.0F, static_cast<float>(display.width), static_cast<float>(display.height),
                              0.0F, 1.0F};
    const Result<void> drawn = draw(target, viewport, {{0, 0}, display});
    vkCmdEndRendering(commands);
    Transition(layouts, commands, shown, ShaderImageLayout(shown));
    return drawn;
}

std::string Size(VkExtent2D size) { return std::to_string(size.width) + "x" + std::to_string(size.height); }

// Logs why the client's upscale draw was left alone, once each time the
// reason changes; an empty reason means the upscaler drew.
void Skipped(const std::string& reason) {
    const std::lock_guard guard(g_skipped_lock);
    if (reason == g_skipped) return;
    g_skipped = reason;
    if (!reason.empty()) std::fprintf(stderr, "[upscale] %s not used: %s\n", SceneEffectName(), reason.c_str());
}

void GiveUp(std::string_view why = {}) {
    if (!g_on.exchange(false, std::memory_order_relaxed)) return;
    std::string reason(why);
    if (reason.empty()) {
        const std::lock_guard guard(g_skipped_lock);
        reason = g_skipped.empty() ? "it never found the client's upscale draw" : g_skipped;
    }
    std::fprintf(stderr, "[upscale] %s could not take over (%s); %s\n", SceneUpscalerName(), reason.c_str(),
                 g_native.load(std::memory_order_relaxed) ? "the 3D world is not anti-aliased"
                                                          : "the 3D world is drawn at 100%");
    std::function<void()> give_up;
    {
        const std::lock_guard guard(g_give_up_lock);
        give_up = std::move(g_give_up);
    }
    if (give_up) give_up();
}

}  // namespace

void SetSceneUpscaling(bool on, upscale::UpscalerKind kind, std::function<void()> give_up) {
    g_kind.store(kind, std::memory_order_relaxed);
    {
        const std::lock_guard guard(g_give_up_lock);
        g_give_up = std::move(give_up);
    }
    g_native.store(false, std::memory_order_relaxed);
    g_on.store(on, std::memory_order_relaxed);
}
void SetSceneAntiAliasing(upscale::UpscalerKind kind) {
    g_kind.store(kind, std::memory_order_relaxed);
    {
        const std::lock_guard guard(g_give_up_lock);
        g_give_up = {};
    }
    g_native.store(true, std::memory_order_relaxed);
    g_on.store(true, std::memory_order_relaxed);
}
bool SceneUpscaling() { return g_on.load(std::memory_order_relaxed); }
bool SceneAntiAliasing() { return SceneUpscaling() && g_native.load(std::memory_order_relaxed); }
const char* SceneUpscalerName() { return upscale::UpscalerName(g_kind.load(std::memory_order_relaxed)); }
void SetSceneSmaa(bool on) { g_smaa.store(on, std::memory_order_relaxed); }
bool SceneSmaa() { return !SceneUpscaling() && g_smaa.load(std::memory_order_relaxed); }
const char* SceneEffectName() { return SceneUpscaling() ? SceneUpscalerName() : SceneSmaa() ? "SMAA" : "SA-RCAS"; }
bool SceneSharpening() { return !SceneUpscaling() && g_sharpness.load(std::memory_order_relaxed) > 0.0F; }
void StopSceneUpscaling(std::string_view why) { GiveUp(why); }
void SetSceneSharpness(float sharpness) {
    g_sharpness.store(std::clamp(sharpness, 0.0F, 1.0F), std::memory_order_relaxed);
}

// The pass's first draw, as the log shows it when no draw had a camera.
std::string DescribeDraw(const CameraMiss& miss) {
    if (miss.first_function == nullptr) return "(no vertex function)";
    std::string out = miss.first_function->name();
    if (const Result<const Function::Compiled*> compiled = miss.first_function->Compile(); compiled) {
        for (const air::Argument& argument : (*compiled)->entry.arguments) {
            if (argument.kind != air::Argument::Kind::kBuffer) continue;
            out += " b" + std::to_string(argument.index) + "=" + argument.type_name + "/" +
                   std::to_string(argument.buffer_size);
        }
    }
    if (miss.first_length == 0) return out + "; slot 0 unbound";
    // No offset: it moves every frame, and Skipped() logs only a changed reason.
    return out + "; slot 0 " + std::to_string(miss.first_length) + " bytes" + (miss.first_private ? ", private" : "");
}

std::optional<upscale::Camera> ReadCamera(const RenderPipeline& pipeline, const StageBindings& vertex,
                                          CameraMiss& miss) {
    const StageBindings::BufferBinding& bound = vertex.buffers[0];
    if (!miss.first_seen) {
        // Numbers only: the log's text is made if it is ever needed.
        miss.first_seen = true;
        miss.first_function = pipeline.descriptor().vertex;
        if (bound.buffer != nullptr) {
            miss.first_length = bound.buffer->length();
            miss.first_private = bound.buffer->contents() == nullptr;
        }
    }
    const air::Argument* const globals = pipeline.vertex_buffer_zero();
    if (globals == nullptr || globals->buffer_size < kGlobalsSize || globals->type_name != "CB0") {
        if (miss.why == nullptr) miss.why = "no draw's vertex shader took Globals";
        return std::nullopt;
    }
    if (bound.buffer == nullptr) {
        miss.why = "Globals was unbound";
    } else if (bound.buffer->contents() == nullptr) {
        miss.why = "Globals is in a private buffer";
    } else if (bound.offset + globals->buffer_size > bound.buffer->length()) {
        miss.why = "Globals runs past the end of its buffer";
        miss.offset = bound.offset;
        miss.length = bound.buffer->length();
    } else {
        const auto* bytes = static_cast<const std::byte*>(bound.buffer->contents()) + bound.offset;
        upscale::Camera camera;
        std::memcpy(camera.view_projection.data(), bytes, sizeof camera.view_projection);
        std::memcpy(camera.position.data(), bytes + kCameraPositionAt, sizeof camera.position);
        bool finite = true;
        for (const float value : camera.view_projection) finite = finite && std::isfinite(value);
        // GUI and loading screens draw with depth too, through a 2D projection
        // whose last row is 0 0 0 1; only a perspective one is the 3D world's.
        const auto& row3 = camera.view_projection;
        const bool perspective = row3[12] != 0.0F || row3[13] != 0.0F || row3[14] != 0.0F;
        if (finite && !perspective) {
            miss.why = "its draws had only a 2D projection";
        } else if (finite) {
            static std::atomic<bool> told{false};
            if (!told.exchange(true)) {
                const auto& m = camera.view_projection;
                std::fprintf(
                    stderr,
                    "[upscale] camera from %s: view-projection row 0 %.3f %.3f %.3f %.3f, row 3 %.3f %.3f %.3f %.3f; "
                    "position %.2f %.2f %.2f\n",
                    pipeline.descriptor().vertex->name().c_str(), m[0], m[1], m[2], m[3], m[12], m[13], m[14], m[15],
                    camera.position[0], camera.position[1], camera.position[2]);
            }
            return camera;
        } else {
            miss.why = "Globals held no camera matrix";
        }
    }
    return std::nullopt;
}

SceneUpscaler::SceneUpscaler(Device& device) : device_(device) {}
SceneUpscaler::~SceneUpscaler() = default;

void SceneUpscaler::NotePass(const PassScene& pass) {
    const std::lock_guard guard(lock_);
    const bool screen = pass.color != nullptr && pass.color->is_drawable();
    if (frame_passes_.size() < kPassesNoted) {
        frame_passes_.push_back(
            {pass.area, pass.drawn, pass.first_sampled, pass.draws, pass.depth != nullptr, screen,
             pass.camera.has_value(), pass.upscaled, pass.camera_miss, pass.color.get()});
    }
    if (!screen) return;
    const int shown = pass.upscaled ? 1 : 0;
    if (shown != last_shown_ && pass.first_sampled.width != 0 && dumps_ < kDumps) {
        ++dumps_;
        std::fprintf(stderr, "[upscale] a frame %s %s, pass by pass:\n", shown != 0 ? "with" : "without",
                     SceneEffectName());
        for (const PassNote& note : frame_passes_) {
            // Passes into the same target share its number: the first pass to draw there.
            std::size_t target = 0;
            while (frame_passes_[target].target != note.target) ++target;
            std::fprintf(stderr, "[upscale]   %s %s into #%zu drew %s, %u draws%s%s%s%s%s\n",
                         note.screen ? "screen" : "pass", Size(note.area).c_str(), target, Size(note.drawn).c_str(),
                         note.draws, note.depth ? ", depth" : "", note.camera ? ", 3D camera" : "",
                         note.first_sampled.width != 0 ? (", first sampled " + Size(note.first_sampled)).c_str() : "",
                         note.upscaled ? ", upscaled" : "",
                         note.depth && !note.camera && note.miss.first_seen
                             ? ("; " + std::string(note.miss.why != nullptr ? note.miss.why : "no camera") +
                                ", first draw " + DescribeDraw(note.miss))
                                   .c_str()
                             : "");
        }
    }
    if (pass.first_sampled.width != 0) last_shown_ = shown;
    frame_passes_.clear();
}

void SceneUpscaler::PassEnded(const PassScene& pass) {
    // An open menu adds a pass onto the drawable the upscaler just drew to: the
    // frame was upscaled, and that pass must not turn the jitter off.
    if (pass.color != nullptr && !pass.upscaled) {
        const std::lock_guard guard(lock_);
        if (shown_on_.lock() == pass.color) return;
    }
    NotePass(pass);
    if (pass.color != nullptr && pass.color->is_drawable()) {
        AdvanceShadowFrame();
        {
            const std::lock_guard guard(lock_);
            screen_area_ = pass.area;
            frame_scene_.reset();
            last_opaque_copies_ = std::exchange(opaque_copies_, 0);
        }
        if (!pass.upscaled && takeover_.FrameShown(pass.largest_target)) GiveUp();
        if (!pass.upscaled && pass.first_sampled.width != 0 && (SceneUpscaling() || SceneSharpening() || SceneSmaa())) {
            // Jitter only helps a frame the upscaler shows; the client's stretch would shake.
            engaged_.store(false, std::memory_order_relaxed);
            Skipped("no screen draw sampled the 3D scene (the first sampled a " + Size(pass.first_sampled) +
                    " texture); " + Describe());
        }
        return;
    }
    if (pass.color == nullptr) return;
    // Without an upscaler, effects run on a full-size 3D pass only and
    // ignore scaled ones, which only upscaling has use for or gives up over.
    const bool scaled = Smaller(pass.drawn, pass.area);
    const bool full_size = SceneSharpening() || SceneAntiAliasing() || SceneSmaa();
    if (scaled == full_size) return;
    // Menus are scaled too, but have no camera.
    if (scaled && pass.camera) takeover_.SceneDrawn(pass.drawn);
    const std::lock_guard guard(lock_);
    if (!scaled && !Same(pass.area, screen_area_)) return;
    bool kept = false;
    for (DrawnPart& part : drawn_) {
        if (part.texture.lock() == pass.color) {
            part.extent = pass.drawn;
            kept = true;
        }
    }
    if (!kept) {
        drawn_[next_drawn_] = {pass.color, pass.drawn};
        next_drawn_ = (next_drawn_ + 1) % drawn_.size();
    }
    if (pass.depth == nullptr) return;
    if (pass.camera) {
        bool opaque = pass.opaque_taken;
        if (!scaled) {
            const std::shared_ptr<Texture> frame_scene = frame_scene_.lock();
            if (frame_scene != nullptr && frame_scene != pass.color) return;
            // A later pass into the same target continues the scene; the copy an earlier one took still stands.
            if (frame_scene != nullptr && scene_) opaque = opaque || scene_->opaque;
            frame_scene_ = pass.color;
        }
        scene_ = Scene{nullptr, pass.drawn, pass.area, *pass.camera, opaque, pass.color};
        scene_->camera.jitter = pass.jitter.value_or(std::array<float, 2>{});
        if (pass.see_through_at != PassScene::kNoDraw) {
            if (pass.solid_after != 0) ++solid_after_passes_;
            if (order_logs_ < 3 || (pass.solid_after != 0 && solid_after_passes_ == 1)) {
                ++order_logs_;
                std::fprintf(stderr,
                             "[upscale] reactive mask: the 3D pass's see-through draws begin after %u of its %u draws, "
                             "%u depth-writing draws after them\n",
                             pass.see_through_at, pass.draws, pass.solid_after);
            }
        }
        scene_depth_ = pass.depth;
    } else {
        cameraless_ = pass.drawn;
        camera_miss_ = pass.camera_miss;
    }
}

std::string SceneUpscaler::Describe() {
    const std::lock_guard guard(lock_);
    if (scene_) return "the 3D pass drew " + Size(scene_->extent);
    if (cameraless_.width != 0) {
        std::string why = "a " + Size(cameraless_) + " pass with depth had no camera: " +
                          (camera_miss_.why != nullptr ? camera_miss_.why : "none of its draws was read");
        if (camera_miss_.length != 0) {
            why +=
                " (offset " + std::to_string(camera_miss_.offset) + " of " + std::to_string(camera_miss_.length) + ")";
        }
        if (camera_miss_.first_seen) why += "; first draw: " + DescribeDraw(camera_miss_);
        return why;
    }
    return "no pass with depth drew part of its target";
}

std::optional<VkExtent2D> SceneUpscaler::Drawn(const Texture& texture) {
    const std::lock_guard guard(lock_);
    for (const DrawnPart& part : drawn_) {
        if (part.texture.lock().get() == &texture) return part.extent;
    }
    return std::nullopt;
}

std::optional<SceneUpscaler::Scene> SceneUpscaler::WithDepth() const {
    std::optional<Scene> out = scene_;
    if (out) out->depth = scene_depth_.lock();
    if (out && out->depth == nullptr) return std::nullopt;
    return out;
}

std::optional<SceneUpscaler::Scene> SceneUpscaler::SceneOf(VkExtent2D extent) {
    const std::lock_guard guard(lock_);
    if (!scene_ || !Same(scene_->extent, extent)) return std::nullopt;
    return WithDepth();
}

std::optional<SceneUpscaler::Scene> SceneUpscaler::SceneSized(VkExtent2D area) {
    const std::lock_guard guard(lock_);
    if (!scene_ || !Same(scene_->area, area)) return std::nullopt;
    return WithDepth();
}

void SceneUpscaler::Used(VkExtent2D render, VkExtent2D display, VkExtent2D area,
                         const std::shared_ptr<Texture>& screen) {
    shown_on_ = screen;
    // Only the upscaled scene's passes are jittered: shadow maps and other
    // passes with the 3D camera are drawn between them and must not count.
    jitter_area_ = area;
    jitter_phases_ = upscale::JitterPhases(render.width, display.width);
    const Hd530Mods& mods = GetHd530Mods();
    if (mods.mip_bias_mode == MipBiasMode::kOff) {
        mip_bias_ = 0.0F;
    } else if (mods.mip_bias_mode == MipBiasMode::kFixed) {
        mip_bias_ = mods.mip_bias_fixed;
    } else {
        static const std::optional<float> bias_override = []() -> std::optional<float> {
            const char* value = std::getenv("NIGHTCAP_SGSR2_MIP_BIAS");
            if (value == nullptr) return std::nullopt;
            return std::strtof(value, nullptr);
        }();
        mip_bias_ = bias_override.value_or(
            std::log2(static_cast<float>(render.width) / static_cast<float>(display.width)) - 1.0F);
    }
    scene_.reset();
    scene_depth_.reset();
    engaged_.store(true, std::memory_order_relaxed);
    ++jitter_index_;
}

Result<std::shared_ptr<Texture>> SceneUpscaler::Shown(const std::shared_ptr<Device>& device,
                                                      const TextureDescriptor& scene, VkExtent2D size) {
    if (shown_ != nullptr && shown_->descriptor().pixel_format == scene.pixel_format &&
        shown_->descriptor().width == size.width && shown_->descriptor().height == size.height) {
        return shown_;
    }
    shown_.reset();
    TextureDescriptor descriptor;
    descriptor.pixel_format = scene.pixel_format;
    descriptor.width = size.width;
    descriptor.height = size.height;
    descriptor.usage = kTextureUsageShaderRead | kTextureUsageRenderTarget;
    descriptor.storage = StorageMode::kPrivate;
    NIGHTCAP_TRY(made, Texture::Create(device, descriptor, true));
    shown_ = std::move(made);
    std::fprintf(stderr, "[upscale] %s shows its result through the client's own draw, from a %ux%u image\n",
                 SceneEffectName(), size.width, size.height);
    return shown_;
}

bool SceneUpscaler::TakesOpaque() {
    if (++opaque_copies_ >= last_opaque_copies_) return true;
    if (!logged_skip_) {
        logged_skip_ = true;
        std::fprintf(stderr,
                     "[upscale] reactive mask: copying the scene once a frame, before the last of its %u passes "
                     "with see-through draws\n",
                     last_opaque_copies_);
    }
    return false;
}

Result<std::shared_ptr<Texture>> SceneUpscaler::Opaque(const std::shared_ptr<Device>& device,
                                                       const TextureDescriptor& scene, VkExtent2D size) {
    if (opaque_ != nullptr && opaque_->descriptor().pixel_format == scene.pixel_format &&
        opaque_->descriptor().width == size.width && opaque_->descriptor().height == size.height) {
        return opaque_;
    }
    opaque_.reset();
    TextureDescriptor descriptor;
    descriptor.pixel_format = scene.pixel_format;
    descriptor.width = size.width;
    descriptor.height = size.height;
    descriptor.usage = kTextureUsageShaderRead;
    descriptor.storage = StorageMode::kPrivate;
    NIGHTCAP_TRY(made, Texture::Create(device, descriptor));
    opaque_ = std::move(made);
    std::fprintf(stderr, "[upscale] reactive mask: copying the 3D scene before its see-through draws, %ux%u\n",
                 size.width, size.height);
    return opaque_;
}

// FSR 2's auto-reactive mask compares the scene before and after its
// see-through draws, which blend and write no depth: copied at the first.
Result<void> CommandBuffer::CaptureSolidScene() {
    if (GetHd530Mods().sgsr2_fast || GetHd530Mods().fast_upscale) {
        static std::atomic<bool> told_lite{false};
        if (!told_lite.exchange(true)) {
            std::fprintf(stderr, "[nightcap-mod] SGSR 2 Lite: skipped opaque reactive-mask copy\n");
        }
        return {};
    }
    State& state = *state_;
    PassScene& scene = state.scene;
    // Only the render-scaled 3D pass, or the full-size one when anti-aliasing:
    // another pass with a camera would overwrite its copy, and a drawable
    // cannot be copied.
    const bool taken = Smaller(scene.drawn, scene.area) || (SceneAntiAliasing() && Same(scene.drawn, scene.area));
    if (scene.color == nullptr || scene.depth == nullptr || !scene.camera || state.render.pipeline == nullptr ||
        scene.color->is_drawable() || !taken) {
        return {};
    }
    const DepthStencil* depth_state = state.render.depth_stencil.get();
    const bool writes_depth = depth_state != nullptr && depth_state->depth_write;
    const ColorTarget& target = state.render.pipeline->descriptor().colors[0];
    if (writes_depth || !target.blending || target.write_mask == 0) {
        if (writes_depth && scene.see_through_at != PassScene::kNoDraw) ++scene.solid_after;
        return {};
    }
    if (scene.see_through_at != PassScene::kNoDraw) return {};
    SceneUpscaler& upscaler = state.device->upscaler();
    if (!Smaller(scene.drawn, scene.area) && !upscaler.WholeScene(scene.area, *scene.color)) return {};
    scene.see_through_at = scene.draws;

    Texture& color = *scene.color;
    const Viewport& v = state.render.viewport;
    VkExtent2D size = scene.area;
    if (v.x == 0.0 && v.y == 0.0) {
        size = {
            std::min(static_cast<std::uint32_t>(std::lround(v.width)), scene.area.width),
            std::min(static_cast<std::uint32_t>(std::lround(v.height)), scene.area.height)};
    }
    // scene.area is in the client's units; a scaled target is smaller.
    const VkExtent3D image = color.LevelExtent(0);
    size = {std::min(size.width, image.width), std::min(size.height, image.height)};
    if (size.width == 0 || size.height == 0) return {};
    std::shared_ptr<Texture> opaque;
    {
        const std::lock_guard guard(upscaler.lock());
        // An earlier pass's copy would only be overwritten by this frame's last.
        if (!upscaler.TakesOpaque()) return {};
        Result<std::shared_ptr<Texture>> made = upscaler.Opaque(state.device, color.descriptor(), size);
        if (!made) {
            static std::once_flag logged;
            std::call_once(logged, [&made] {
                std::fprintf(stderr, "[upscale] reactive mask off: %s\n", made.error().message.c_str());
            });
            return {};
        }
        opaque = *made;
    }
    const VkCommandBuffer commands = state.submission.recording.commands;
    if (state.pass_state->rendering) {
        state.StopRendering();
        ++state.counts.splits;
    }
    if (state.trace.on()) state.trace.Step(commands, state.device->vulkan(), "opaque copy");
    state.Transition(commands, color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    state.Transition(commands, *opaque, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    state.Touch(opaque);
    const VkImageSubresourceLayers layers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    const VkExtent3D extent{size.width, size.height, 1};
    if (color.descriptor().sample_count > 1) {
        const VkImageResolve region{layers, {}, layers, {}, extent};
        vkCmdResolveImage(commands, color.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, opaque->image(),
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    } else {
        const VkImageCopy region{layers, {}, layers, {}, extent};
        vkCmdCopyImage(commands, color.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, opaque->image(),
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
    state.Transition(commands, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    if (state.trace.on()) state.trace.Step(commands, state.device->vulkan(), nullptr);
    scene.opaque_taken = true;
    return {};
}

std::optional<SceneJitter> SceneUpscaler::PassJitter(VkExtent2D area) {
    static const bool off = [] {
        const char* value = std::getenv("NIGHTCAP_SGSR2_JITTER");
        return value != nullptr && std::string_view(value) == "0";
    }();
    if (off || !engaged_.load(std::memory_order_relaxed)) return std::nullopt;
    const std::lock_guard guard(lock_);
    if (GetHd530Mods().fast_upscale) {
        if (!Same(area, jitter_area_)) return std::nullopt;
        return SceneJitter{{0.0F, 0.0F}, mip_bias_};
    }
    if (sub_pixel_bits_ < 0) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(device_.vulkan().physical_device(), &properties);
        sub_pixel_bits_ = static_cast<int>(properties.limits.viewportSubPixelBits);
        std::fprintf(stderr, "[upscale] %s jitter: %s (viewport sub-pixel bits %d)\n", SceneUpscalerName(),
                     sub_pixel_bits_ >= kJitterSubPixelBits ? "on" : "off, the GPU rounds viewports", sub_pixel_bits_);
    }
    // Only passes the size of the last 3D scene's: shadow maps are
    // depth-only and post-processing has no depth, so neither gets here.
    if (sub_pixel_bits_ < kJitterSubPixelBits || jitter_phases_ == 0 || !Same(area, jitter_area_)) return std::nullopt;
    return SceneJitter{upscale::JitterAt(jitter_index_, jitter_phases_), mip_bias_};
}

bool SceneUpscaler::WholeScene(VkExtent2D area, const Texture& color) {
    const std::lock_guard guard(lock_);
    const std::shared_ptr<Texture> frame_scene = frame_scene_.lock();
    return Same(area, screen_area_) && (frame_scene == nullptr || frame_scene.get() == &color);
}

SceneMatch SceneUpscaler::Candidates() {
    const std::lock_guard guard(lock_);
    SceneMatch out;
    if (!scene_) return out;
    out.any = true;
    out.area = scene_->area;
    std::size_t next = 0;
    for (const DrawnPart& part : drawn_) {
        if (!Same(part.extent, scene_->extent)) continue;
        if (const std::shared_ptr<Texture> texture = part.texture.lock()) out.textures[next++] = texture.get();
    }
    return out;
}

bool SceneMatch::Fits(const Texture* texture) const {
    if (!any) return false;
    if (Same(texture->asked(), area)) return true;
    for (const Texture* candidate : textures) {
        if (candidate == texture) return true;
    }
    return false;
}

void SceneUpscaler::NoteShownImage(bool own) {
    if (std::exchange(shows_own_image_, own ? 1 : 0) == (own ? 1 : 0)) return;
    std::fprintf(stderr, "[upscale] the screen shows %s\n",
                 own ? "the 3D pass's own image" : "an image made from the 3D pass after it ended");
}

void SceneUpscaler::Sharpened(const std::shared_ptr<Texture>& screen) {
    shown_on_ = screen;
    scene_.reset();
    scene_depth_.reset();
}

upscale::Sharpener* SceneUpscaler::SceneSharpener() {
    if (sharpener_ == nullptr && !sharpener_failed_) {
        Result<std::unique_ptr<upscale::Sharpener>> made = upscale::Sharpener::Create(device_.vulkan());
        if (made) {
            sharpener_ = std::move(*made);
            std::fprintf(stderr, "[upscale] SA-RCAS sharpens the 3D world without an upscaler\n");
        } else {
            sharpener_failed_ = true;
            std::fprintf(stderr, "[upscale] SA-RCAS is off: %s\n", made.error().message.c_str());
        }
    }
    return sharpener_.get();
}

upscale::Smaa* SceneUpscaler::SceneSmoother() {
    if (smaa_ == nullptr && !smaa_failed_) {
        Result<std::unique_ptr<upscale::Smaa>> made = upscale::Smaa::Create(device_.vulkan());
        if (made) {
            smaa_ = std::move(*made);
        } else {
            smaa_failed_ = true;
            std::fprintf(stderr, "[upscale] SMAA is off: %s\n", made.error().message.c_str());
        }
    }
    return smaa_.get();
}

Result<std::shared_ptr<Texture>> SceneUpscaler::Smoothed(const std::shared_ptr<Device>& device,
                                                         const TextureDescriptor& scene, VkExtent2D size) {
    if (smoothed_ != nullptr && smoothed_->descriptor().pixel_format == scene.pixel_format &&
        smoothed_->descriptor().width == size.width && smoothed_->descriptor().height == size.height) {
        return smoothed_;
    }
    smoothed_.reset();
    TextureDescriptor descriptor;
    descriptor.pixel_format = scene.pixel_format;
    descriptor.width = size.width;
    descriptor.height = size.height;
    descriptor.usage = kTextureUsageShaderRead | kTextureUsageRenderTarget;
    descriptor.storage = StorageMode::kPrivate;
    NIGHTCAP_TRY(made, Texture::Create(device, descriptor, true));
    smoothed_ = std::move(made);
    return smoothed_;
}

upscale::FgDepthResolver* SceneUpscaler::FgDepthResolver() {
    if (fg_depth_resolver_ == nullptr && !fg_depth_failed_) {
        Result<std::unique_ptr<upscale::FgDepthResolver>> made = upscale::FgDepthResolver::Create(device_.vulkan());
        if (made) {
            fg_depth_resolver_ = std::move(*made);
        } else {
            fg_depth_failed_ = true;
            std::fprintf(stderr, "[nightcap-mod] Nightcap-FG depth resolver off: %s\n", made.error().message.c_str());
        }
    }
    return fg_depth_resolver_.get();
}

Result<std::shared_ptr<Texture>> SceneUpscaler::FgDepth(const std::shared_ptr<Device>& device, std::size_t slot,
                                                        VkExtent2D size) {
    slot %= kFgRing;
    std::shared_ptr<Texture>& entry = fg_depth_ring_[slot];
    if (entry != nullptr && entry->descriptor().width == size.width && entry->descriptor().height == size.height) {
        return entry;
    }
    entry.reset();
    TextureDescriptor desc;
    desc.pixel_format = 55;  // R32Float
    desc.width = size.width;
    desc.height = size.height;
    desc.usage = kTextureUsageShaderRead | kTextureUsageShaderWrite;
    desc.storage = StorageMode::kPrivate;
    NIGHTCAP_TRY(made, Texture::Create(device, desc, false));
    entry = std::move(made);
    return entry;
}

Result<std::shared_ptr<Texture>> SceneUpscaler::FgPure3d(const std::shared_ptr<Device>& device, std::size_t slot,
                                                         const TextureDescriptor& drawable_desc, VkExtent2D size) {
    slot %= kFgRing;
    std::shared_ptr<Texture>& entry = fg_pure3d_ring_[slot];
    if (entry != nullptr && entry->descriptor().pixel_format == drawable_desc.pixel_format &&
        entry->descriptor().width == size.width && entry->descriptor().height == size.height) {
        return entry;
    }
    entry.reset();
    TextureDescriptor desc;
    desc.pixel_format = drawable_desc.pixel_format;
    desc.width = size.width;
    desc.height = size.height;
    desc.usage = kTextureUsageShaderRead;
    desc.storage = StorageMode::kPrivate;
    NIGHTCAP_TRY(made, Texture::Create(device, desc, false));
    entry = std::move(made);
    return entry;
}

upscale::Upscaler* SceneUpscaler::Upscaler() {
    if (upscaler_ == nullptr && !failed_) {
        Result<std::unique_ptr<upscale::Upscaler>> made =
            upscale::Upscaler::Create(g_kind.load(std::memory_order_relaxed), device_.vulkan(), device_.queue_lock());
        if (made) {
            upscaler_ = std::move(*made);
        } else {
            failed_ = true;
            std::fprintf(stderr, "[upscale] %s is off: %s\n", SceneUpscalerName(), made.error().message.c_str());
        }
    }
    return upscaler_.get();
}

Result<std::shared_ptr<Texture>> CommandBuffer::UpscaleScene(VkCommandBuffer commands, Primitive primitive) {
    State& state = *state_;
    PassScene& scene = state.scene;
    const bool smaa = SceneSmaa();
    const bool sharpen = !smaa && SceneSharpening();
    const bool effect = SceneUpscaling() || sharpen || smaa;
    if (!effect || scene.upscaled || scene.color == nullptr || !scene.color->is_drawable()) {
        return nullptr;
    }
    // The client's upscale draw is not always the screen's first: a frame can
    // start with a fill that samples a 1x1 texture. Each draw is tried.
    const std::shared_ptr<Texture>& source =
        (*state.bindings)[static_cast<std::size_t>(air::Stage::kFragment)].textures[0];
    if (source == nullptr || source->is_drawable() || source->descriptor().sample_count != 1) return nullptr;
    SceneUpscaler& upscaler = state.device->upscaler();
    const VkExtent3D level = source->LevelExtent(0);
    const VkExtent2D size{level.width, level.height};
    if (scene.first_sampled.width == 0) scene.first_sampled = size;
    if ((source->descriptor().usage & kTextureUsageRenderTarget) != 0) {
        scene.largest_target = {
            std::max(scene.largest_target.width, size.width), std::max(scene.largest_target.height, size.height)};
    }
    // One lock a screen pass; then only the draw that can be the scene's takes it.
    if (!scene.match) scene.match = upscaler.Candidates();
    if (!scene.match->Fits(source.get())) return nullptr;
    const std::optional<VkExtent2D> drawn = upscaler.Drawn(*source);
    std::optional<SceneUpscaler::Scene> frame = drawn ? upscaler.SceneOf(*drawn) : std::nullopt;
    // Post-processing can fill all of a target the scene drew part of.
    if (!frame) frame = upscaler.SceneSized(source->asked());
    if (!frame) return nullptr;
    const VkExtent2D render = frame->extent;
    const Viewport& v = state.render.viewport;
    const VkExtent2D display{
        static_cast<std::uint32_t>(std::lround(v.width)), static_cast<std::uint32_t>(std::lround(v.height))};
    const bool full_size = sharpen || smaa || SceneAntiAliasing();
    if (full_size ? !Same(display, render) : (display.width <= render.width || display.height <= render.height)) {
        return nullptr;
    }

    const std::lock_guard guard(upscaler.lock());
    upscaler.NoteShownImage(frame->color.lock() == source);
    // SMAA reads all of its picture, so one the 3D pass only part filled would smear stale pixels in.
    if (smaa && !Same(size, render)) {
        Skipped("the 3D pass drew " + Size(render) + " of a " + Size(size) + " image");
        return nullptr;
    }
    const bool sharpened_smaa = smaa && g_sharpness.load(std::memory_order_relaxed) > 0.0F;
    const bool fast_upscale = !sharpen && !smaa && !SceneAntiAliasing() && GetHd530Mods().fast_upscale;
    upscale::Upscaler* const chosen = (sharpen || smaa || fast_upscale) ? nullptr : upscaler.Upscaler();
    upscale::Sharpener* const sharpener =
        (sharpen || sharpened_smaa || fast_upscale) ? upscaler.SceneSharpener() : nullptr;
    upscale::Smaa* const smoother = smaa ? upscaler.SceneSmoother() : nullptr;
    if (smaa ? smoother == nullptr : chosen == nullptr && sharpener == nullptr) {
        Skipped("it failed to start");
        return nullptr;
    }
    // The client's draw reads the scene's `render` corner of `size` and fills
    // `display`: the upscaler's result goes in that corner of a larger image.
    const VkExtent2D shown_size{
        static_cast<std::uint32_t>(std::lround(static_cast<double>(display.width) * size.width / render.width)),
        static_cast<std::uint32_t>(std::lround(static_cast<double>(display.height) * size.height / render.height))};
    const Result<std::shared_ptr<Texture>> shown = upscaler.Shown(state.device, source->descriptor(), shown_size);
    if (!shown) {
        Skipped("no image to show its result in: " + shown.error().message);
        return nullptr;
    }
    Skipped("");
    // Tried once a pass: a failure below is logged and the client's draw runs.
    scene.upscaled = true;
    state.StopRendering();
    const VkQueryPool timing =
        std::exchange(state.submission.upscale_timed, true) ? VK_NULL_HANDLE : state.submission.recording.timing;
    std::function<void(const char*)> step;
    if (state.trace.on()) {
        step = [&state, commands](const char* name) { state.trace.Step(commands, state.device->vulkan(), name); };
    }
    gpu_timing::Write(commands, timing, gpu_timing::kUpscaleStart);
    Result<void> done;
    if (smaa) {
        state.Transition(commands, *source, ShaderImageLayout(*source));
        if (step) step("smaa");
        done = smoother->Record(commands, source->view(), state.LayoutOf(*source), size);
        // Sharpened, the blend goes to an image of its own first.
        std::shared_ptr<Texture> blended = *shown;
        if (done && sharpener != nullptr) {
            if (Result<std::shared_ptr<Texture>> made = upscaler.Smoothed(state.device, source->descriptor(), size);
                made) {
                blended = *made;
            } else {
                done = std::unexpected(made.error());
            }
        }
        if (done) {
            // SMAA draws all `size` pixels, which Shown holds at full size too.
            done = ShowIn(state.layouts, commands, *blended, size, [&](const auto& target, const auto&, const auto&) {
                return smoother->Draw(commands, target);
            });
            state.Touch(blended);
        }
        if (done && blended != *shown) {
            if (step) step("sharpen");
            const VkImageLayout blended_layout = state.LayoutOf(*blended);
            done = ShowIn(state.layouts, commands, **shown, display,
                          [&](const auto& target, const auto& viewport, const auto& scissor) {
                              return sharpener->Draw(commands, blended->view(), blended_layout, render, target,
                                                     viewport, scissor);
                          });
        }
    } else if (sharpen || fast_upscale) {
        std::shared_ptr<Texture> fg_depth;
        if (fast_upscale) {
            static std::atomic<bool> told_fast_up{false};
            if (!told_fast_up.exchange(true)) {
                std::fprintf(stderr,
                             "[nightcap-mod] Fast 1-Pass Upscale active (%ux%u -> %ux%u, skipping SGSR 2)\n",
                             render.width, render.height, display.width, display.height);
            }
            const std::size_t fg_slot = upscaler.NextFgSlot();
            VkExtent2D depth_ext{};
            if (frame->depth != nullptr) {
                if (upscale::FgDepthResolver* const resolver = upscaler.FgDepthResolver(); resolver != nullptr) {
                    depth_ext = {std::max(1U, (display.width + 3U) / 4U),
                                 std::max(1U, (display.height + 3U) / 4U)};
                    if (Result<std::shared_ptr<Texture>> made =
                            upscaler.FgDepth(state.device, fg_slot, depth_ext);
                        made) {
                        fg_depth = *made;
                        Texture& src_d = *frame->depth;
                        state.Transition(commands, src_d, ShaderImageLayout(src_d));
                        state.Touch(frame->depth);
                        state.Transition(commands, *fg_depth, VK_IMAGE_LAYOUT_GENERAL);
                        state.Touch(fg_depth);
                        if (Result<void> r = resolver->Record(commands, src_d.view(), state.LayoutOf(src_d),
                                                              src_d.descriptor().sample_count, render,
                                                              fg_depth->view(), depth_ext);
                            !r) {
                            fg_depth.reset();
                        } else {
                            state.Transition(commands, *fg_depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        }
                    }
                }
            }
            if (GetHd530Mods().framegen) {
                const upscale::Reprojection reproj = upscaler.history().Next(frame->camera);
                scene.fg_depth = fg_depth;
                scene.fg_reproj = reproj;
                scene.fg_slot = fg_slot;
                FrameGenCamera pkt;
                pkt.clip_to_previous = reproj.clip_to_previous_columns;
                pkt.reset = reproj.reset;
                if (fg_depth != nullptr) {
                    pkt.depth_view = fg_depth->view();
                    pkt.depth_extent = depth_ext;
                    pkt.depth_keep = fg_depth;
                }
                PublishFrameGenScene(std::move(pkt));
            }
        }
        state.Transition(commands, *source, ShaderImageLayout(*source));
        if (step) step(fast_upscale ? "fast_upscale" : "sharpen");
        const VkImageLayout source_layout = state.LayoutOf(*source);
        const VkImageView depth_view = fg_depth != nullptr ? fg_depth->view() : VK_NULL_HANDLE;
        const VkImageLayout depth_layout =
            fg_depth != nullptr ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        done = ShowIn(state.layouts, commands, **shown, display,
                      [&](const auto& target, const auto& viewport, const auto& scissor) {
                          return sharpener->Draw(commands, source->view(), source_layout, render, target, viewport,
                                                 scissor, depth_view, depth_layout, fast_upscale);
                      });
    } else {
        Texture& depth = *frame->depth;
        state.Transition(commands, depth, ShaderImageLayout(depth));
        state.Touch(frame->depth);
        upscale::SceneInputs inputs;
        inputs.color = source->view();
        inputs.color_layout = state.LayoutOf(*source);
        inputs.depth = depth.view();
        inputs.depth_layout = state.LayoutOf(depth);
        inputs.depth_samples = depth.descriptor().sample_count;
        inputs.render = render;
        inputs.display = display;
        inputs.camera = upscaler.history().Next(frame->camera);
        if (GetHd530Mods().framegen) {
            const std::size_t fg_slot = upscaler.NextFgSlot();
            std::shared_ptr<Texture> fg_depth;
            VkExtent2D depth_ext{};
            if (upscale::FgDepthResolver* const resolver = upscaler.FgDepthResolver(); resolver != nullptr) {
                depth_ext = {std::max(1U, (display.width + 3U) / 4U), std::max(1U, (display.height + 3U) / 4U)};
                if (Result<std::shared_ptr<Texture>> made = upscaler.FgDepth(state.device, fg_slot, depth_ext); made) {
                    fg_depth = *made;
                    state.Transition(commands, *fg_depth, VK_IMAGE_LAYOUT_GENERAL);
                    state.Touch(fg_depth);
                    if (Result<void> r = resolver->Record(commands, depth.view(), state.LayoutOf(depth),
                                                          depth.descriptor().sample_count, render, fg_depth->view(),
                                                          depth_ext);
                        !r) {
                        fg_depth.reset();
                    } else {
                        state.Transition(commands, *fg_depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    }
                }
            }
            scene.fg_depth = fg_depth;
            scene.fg_reproj = inputs.camera;
            scene.fg_slot = fg_slot;
            FrameGenCamera pkt;
            pkt.clip_to_previous = inputs.camera.clip_to_previous_columns;
            pkt.reset = inputs.camera.reset;
            if (fg_depth != nullptr) {
                pkt.depth_view = fg_depth->view();
                pkt.depth_extent = depth_ext;
                pkt.depth_keep = fg_depth;
            }
            PublishFrameGenScene(std::move(pkt));
        }
        if (const std::shared_ptr<Texture>& opaque = upscaler.opaque(); !GetHd530Mods().sgsr2_fast && frame->opaque &&
                                                                        opaque != nullptr &&
                                                                        opaque->descriptor().width >= render.width &&
                                                                        opaque->descriptor().height >= render.height) {
            state.Transition(commands, *opaque, ShaderImageLayout(*opaque));
            state.Touch(opaque);
            inputs.opaque = opaque->view();
            inputs.opaque_layout = state.LayoutOf(*opaque);
        }
        inputs.step = step;
        done = chosen->Record(commands, inputs);
        if (step) step("sharpen");
        if (done) {
            done = ShowIn(state.layouts, commands, **shown, display,
                          [&](const auto& target, const auto& viewport, const auto& scissor) {
                              return chosen->Draw(commands, target, viewport, scissor);
                          });
        }
    }
    if (step) step(nullptr);
    gpu_timing::Write(commands, timing, gpu_timing::kUpscaleEnd);
    NIGHTCAP_TRY_VOID(state.BeginRendering());
    // Our pipelines left the client's state undefined: all of it is sent again.
    *state.emitted_state = {};
    const float no_blend_colour[4] = {};
    vkCmdSetBlendConstants(commands, no_blend_colour);
    state.emitted_state->blend_constants = true;
    state.render.dirty = kDirtyEverything;
    if (!done) {
        std::fprintf(stderr, "[upscale] %s skipped a frame: %s\n", SceneEffectName(), done.error().message.c_str());
        NIGHTCAP_TRY_VOID(PrepareDraw(primitive, true));
        return nullptr;
    }
    if (sharpen || smaa) {
        upscaler.Sharpened(scene.color);
    } else {
        upscaler.Swapped();
        upscaler.Used(render, display, scene.area, scene.color);
    }
    state.Touch(*shown);
    std::shared_ptr<Texture> replaced = source;
    SetTexture(air::Stage::kFragment, 0, *shown);
    if (Result<VkCommandBuffer> again = PrepareDraw(primitive, true); !again) {
        SetTexture(air::Stage::kFragment, 0, replaced);
        return std::unexpected(again.error());
    }
    return replaced;
}

Result<void> CommandBuffer::CapturePure3dScene(VkCommandBuffer commands) {
    State& state = *state_;
    PassScene& scene = state.scene;
    if (!GetHd530Mods().framegen || !scene.fg_reproj || scene.color == nullptr || !scene.color->is_drawable()) {
        return {};
    }
    if (!GetHd530Mods().fg_split) {
        scene.fg_reproj.reset();
        scene.fg_depth.reset();
        return {};
    }
    Texture& color = *scene.color;
    const VkExtent3D ext3 = color.LevelExtent(0);
    const VkExtent2D extent{ext3.width, ext3.height};
    if (extent.width == 0 || extent.height == 0) {
        scene.fg_reproj.reset();
        scene.fg_depth.reset();
        return {};
    }
    SceneUpscaler& upscaler = state.device->upscaler();
    std::shared_ptr<Texture> pure3d;
    {
        const std::lock_guard guard(upscaler.lock());
        Result<std::shared_ptr<Texture>> made =
            upscaler.FgPure3d(state.device, scene.fg_slot, color.descriptor(), extent);
        if (!made) {
            scene.fg_reproj.reset();
            scene.fg_depth.reset();
            return {};
        }
        pure3d = *made;
    }
    if (state.pass_state->rendering) {
        state.StopRendering();
        ++state.counts.splits;
    }
    state.Transition(commands, color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    state.Transition(commands, *pure3d, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    state.Touch(pure3d);
    VkImageCopy copy{};
    copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.extent = {extent.width, extent.height, 1};
    vkCmdCopyImage(commands, color.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, pure3d->image(),
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    state.Transition(commands, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    state.Transition(commands, *pure3d, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    FrameGenCamera pkt;
    pkt.clip_to_previous = scene.fg_reproj->clip_to_previous_columns;
    pkt.reset = scene.fg_reproj->reset;
    pkt.pure3d_view = pure3d->view();
    pkt.pure3d_extent = extent;
    pkt.pure3d_keep = std::move(pure3d);
    if (scene.fg_depth != nullptr) {
        const VkExtent3D dext3 = scene.fg_depth->LevelExtent(0);
        pkt.depth_view = scene.fg_depth->view();
        pkt.depth_extent = {dext3.width, dext3.height};
        pkt.depth_keep = std::move(scene.fg_depth);
    }
    PublishFrameGenScene(std::move(pkt));
    scene.fg_reproj.reset();
    scene.fg_depth.reset();
    return {};
}

}
