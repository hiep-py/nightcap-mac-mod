// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

// The command buffer's draws, dispatches and mipmap generation.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

#include "ao_scale.h"
#include "bloom_scale.h"
#include "command_state.h"
#include "hd530_mods.h"
#include "nightcap/metal/upscale.h"
#include "render_scale.h"

namespace nightcap::metal {
namespace {

using graphics::VulkanFail;

constexpr std::uint32_t kAllSets = 7;

std::uint32_t SetBit(air::SlotKind kind) { return kDirtySets << static_cast<std::uint32_t>(kind); }

bool PipelineReads(const RenderState& render, air::Stage stage, air::SlotKind kind, std::uint64_t slot) {
    return render.pipeline == nullptr || render.pipeline->layout().Reads(stage, kind, slot);
}

bool ShouldSkipDraw(const RenderPipeline* pipeline) {
    if (pipeline == nullptr) return false;
    const std::uint8_t flags = pipeline->skip_flags();
    if (flags == kSkipNone) return false;
    const Hd530Mods& mods = GetHd530Mods();
    if ((flags & kSkipAo) != 0 && mods.ao_off) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) std::fprintf(stderr, "[nightcap-mod] AO passes disabled\n");
        return true;
    }
    if ((flags & kSkipSunRays) != 0 && mods.skip_sunrays) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) std::fprintf(stderr, "[nightcap-mod] SunRays passes disabled\n");
        return true;
    }
    if ((flags & kSkipClouds) != 0 && mods.skip_clouds) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) std::fprintf(stderr, "[nightcap-mod] Clouds passes disabled\n");
        return true;
    }
    if ((flags & kSkipDof) != 0 && mods.skip_dof) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) std::fprintf(stderr, "[nightcap-mod] DoF passes disabled\n");
        return true;
    }
    return false;
}

bool PipelineFetches(const RenderState& render, air::Stage stage, std::uint64_t slot) {
    return stage == air::Stage::kVertex &&
           (render.pipeline == nullptr || (render.pipeline->vertex_buffers() & (1U << slot)) != 0);
}

template <class T>
bool Changed(std::optional<T>& last, const T& now, EncodeCounts& counts) {
    if (last.has_value() && std::memcmp(&*last, &now, sizeof(T)) == 0) {
        ++counts.state_skipped;
        return false;
    }
    last = now;
    ++counts.state_calls;
    return true;
}

VkStencilOpState StencilOps(const std::optional<StencilFace>& face) {
    VkStencilOpState ops{};
    ops.compareOp = VK_COMPARE_OP_ALWAYS;
    if (!face) return ops;
    // MTLStencilOperation and MTLCompareFunction count as Vulkan's do.
    const auto op = [](std::uint64_t value) {
        return static_cast<VkStencilOp>(std::min<std::uint64_t>(value, VK_STENCIL_OP_DECREMENT_AND_WRAP));
    };
    ops.failOp = op(face->stencil_fail);
    ops.depthFailOp = op(face->depth_fail);
    ops.passOp = op(face->pass);
    ops.compareOp = static_cast<VkCompareOp>(std::min<std::uint64_t>(face->compare, VK_COMPARE_OP_ALWAYS));
    ops.compareMask = face->read_mask;
    ops.writeMask = face->write_mask;
    return ops;
}

void SetDepthStencilState(VkCommandBuffer commands, const DepthStencil& state, const PassState& pass,
                          EmittedState& emitted, EncodeCounts& counts) {
    const bool depth = pass.has_depth && (state.depth_write || state.depth_compare != VK_COMPARE_OP_ALWAYS);
    if (Changed(emitted.depth_test, std::uint32_t{depth}, counts))
        vkCmdSetDepthTestEnable(commands, depth ? VK_TRUE : VK_FALSE);
    if (Changed(emitted.depth_write, std::uint32_t{state.depth_write}, counts)) {
        vkCmdSetDepthWriteEnable(commands, state.depth_write ? VK_TRUE : VK_FALSE);
    }
    const auto compare = static_cast<VkCompareOp>(std::min<std::uint64_t>(state.depth_compare, VK_COMPARE_OP_ALWAYS));
    if (Changed(emitted.depth_compare, static_cast<std::uint32_t>(compare), counts))
        vkCmdSetDepthCompareOp(commands, compare);
    const bool stencil = pass.has_stencil && (state.front || state.back);
    if (Changed(emitted.stencil_test, std::uint32_t{stencil}, counts)) {
        vkCmdSetStencilTestEnable(commands, stencil ? VK_TRUE : VK_FALSE);
    }
    const std::pair<VkStencilFaceFlags, VkStencilOpState> faces[] = {
        {VK_STENCIL_FACE_FRONT_BIT, StencilOps(state.front)}, {VK_STENCIL_FACE_BACK_BIT, StencilOps(state.back)}};
    for (std::size_t i = 0; i < 2; ++i) {
        const auto& [face, ops] = faces[i];
        const std::array<std::uint32_t, 6> now{
            static_cast<std::uint32_t>(ops.failOp),
            static_cast<std::uint32_t>(ops.passOp),
            static_cast<std::uint32_t>(ops.depthFailOp),
            static_cast<std::uint32_t>(ops.compareOp),
            ops.compareMask,
            ops.writeMask};
        const std::optional<std::array<std::uint32_t, 6>> last = std::exchange(emitted.stencil[i], now);
        if (last == now) {
            ++counts.state_skipped;
            continue;
        }
        if (!last || !std::equal(now.begin(), now.begin() + 4, last->begin())) {
            vkCmdSetStencilOp(commands, face, ops.failOp, ops.passOp, ops.depthFailOp, ops.compareOp);
            ++counts.state_calls;
        }
        if (!last || (*last)[4] != now[4]) {
            vkCmdSetStencilCompareMask(commands, face, ops.compareMask);
            ++counts.state_calls;
        }
        if (!last || (*last)[5] != now[5]) {
            vkCmdSetStencilWriteMask(commands, face, ops.writeMask);
            ++counts.state_calls;
        }
    }
}

VkPrimitiveTopology Topology(Primitive primitive) {
    switch (primitive) {
    case Primitive::kPoint: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case Primitive::kLine: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case Primitive::kLineStrip: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case Primitive::kTriangle: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case Primitive::kTriangleStrip: break;
    }
    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
}

std::array<float, 2> PositionScale(const PassState& pass) {
    if (pass.area.width == 0 || pass.area.height == 0 || pass.asked.width == 0 || pass.asked.height == 0) {
        return {1.0F, 1.0F};
    }
    return {
        static_cast<float>(pass.asked.width) / static_cast<float>(pass.area.width),
        static_cast<float>(pass.asked.height) / static_cast<float>(pass.area.height)};
}

}  // namespace

void CommandBuffer::SetBuffer(air::Stage stage, std::uint64_t slot, const std::shared_ptr<Buffer>& buffer,
                              std::uint64_t offset) {
    if (Recorder* const tape = tape_) {
        tape->SetBuffer(stage, slot, buffer, offset);
        return;
    }
    if (state_->recorder != nullptr) return;
    if (slot >= kBufferSlots || state_->bindings == nullptr) return;
    StageBindings::BufferBinding& binding = (*state_->bindings)[static_cast<std::size_t>(stage)].WriteBuffer(slot);
    RenderState& render = state_->render;
    const bool reads = PipelineReads(render, stage, air::SlotKind::kBuffer, slot);
    if (binding.buffer != buffer) {
        binding.buffer = buffer;
        if (reads) render.dirty |= SetBit(air::SlotKind::kBuffer);
    } else if (binding.offset == offset) {
        return;
    }
    binding.offset = offset;
    if (reads) render.dirty |= kDirtyOffsets;
    if (PipelineFetches(render, stage, slot)) render.dirty |= kDirtyVertexBuffers;
}

void CommandBuffer::SetBufferOffset(air::Stage stage, std::uint64_t slot, std::uint64_t offset) {
    if (Recorder* const tape = tape_) {
        tape->SetBufferOffset(stage, slot, offset);
        return;
    }
    if (state_->recorder != nullptr) return;
    if (slot >= kBufferSlots || state_->bindings == nullptr) return;
    std::uint64_t& bound = (*state_->bindings)[static_cast<std::size_t>(stage)].WriteBuffer(slot).offset;
    if (bound == offset) return;
    bound = offset;
    RenderState& render = state_->render;
    if (PipelineReads(render, stage, air::SlotKind::kBuffer, slot)) render.dirty |= kDirtyOffsets;
    if (PipelineFetches(render, stage, slot)) render.dirty |= kDirtyVertexBuffers;
}

void CommandBuffer::SetTexture(air::Stage stage, std::uint64_t slot, const std::shared_ptr<Texture>& texture) {
    if (Recorder* const tape = tape_) {
        tape->SetTexture(stage, slot, texture);
        return;
    }
    if (state_->recorder != nullptr) return;
    if (slot >= kTextureSlots || state_->bindings == nullptr) return;
    std::shared_ptr<Texture>& bound = (*state_->bindings)[static_cast<std::size_t>(stage)].WriteTexture(slot);
    if (bound == texture) return;
    bound = texture;
    if (PipelineReads(state_->render, stage, air::SlotKind::kTexture, slot)) {
        state_->render.dirty |= SetBit(air::SlotKind::kTexture);
    }
}

void CommandBuffer::SetSampler(air::Stage stage, std::uint64_t slot, const std::shared_ptr<Sampler>& sampler) {
    if (Recorder* const tape = tape_) {
        tape->SetSampler(stage, slot, sampler);
        return;
    }
    if (state_->recorder != nullptr) return;
    if (slot >= kSamplerSlots || state_->bindings == nullptr) return;
    std::shared_ptr<Sampler>& bound = (*state_->bindings)[static_cast<std::size_t>(stage)].WriteSampler(slot);
    if (bound == sampler) return;
    bound = sampler;
    if (PipelineReads(state_->render, stage, air::SlotKind::kSampler, slot)) {
        state_->render.dirty |= SetBit(air::SlotKind::kSampler);
    }
}

void CommandBuffer::SetBuffer(air::Stage stage, std::uint64_t slot, void* handle, Lookup<Buffer> lookup,
                              std::uint64_t offset) {
    if (Recorder* const tape = tape_) {
        tape->SetBuffer(stage, slot, handle, lookup, offset);
        return;
    }
    if (state_->recorder != nullptr) return;
    std::shared_ptr<Buffer> keep;
    SetBuffer(stage, slot, lookup(handle, keep), offset);
}

void CommandBuffer::SetTexture(air::Stage stage, std::uint64_t slot, void* handle, Lookup<Texture> lookup) {
    if (Recorder* const tape = tape_) {
        tape->SetTexture(stage, slot, handle, lookup);
        return;
    }
    if (state_->recorder != nullptr) return;
    std::shared_ptr<Texture> keep;
    SetTexture(stage, slot, lookup(handle, keep));
}

void CommandBuffer::SetSampler(air::Stage stage, std::uint64_t slot, void* handle, Lookup<Sampler> lookup) {
    if (Recorder* const tape = tape_) {
        tape->SetSampler(stage, slot, handle, lookup);
        return;
    }
    if (state_->recorder != nullptr) return;
    std::shared_ptr<Sampler> keep;
    SetSampler(stage, slot, lookup(handle, keep));
}

void CommandBuffer::ResetKernelBindings() {
    if (Recorder* const tape = tape_) {
        tape->Mark(Op::kResetKernel);
        return;
    }
    if (state_->recorder != nullptr) return;
    if (state_->bindings != nullptr) (*state_->bindings)[static_cast<std::size_t>(air::Stage::kKernel)].Clear();
}

void CommandBuffer::SetRenderPipeline(const std::shared_ptr<RenderPipeline>& pipeline) {
    if (Recorder* const tape = tape_) {
        tape->SetRenderPipeline(pipeline);
        return;
    }
    if (state_->recorder != nullptr) return;
    RenderState& render = state_->render;
    if (render.pipeline == pipeline) return;
    render.pipeline = pipeline;
    render.made = VK_NULL_HANDLE;
    // Another pipeline has another layout, which unbinds what the last bound.
    render.dirty |= kAllSets * kDirtySets | kDirtyOffsets | kDirtyVertexBuffers;
}

void CommandBuffer::SetDepthStencil(std::shared_ptr<const DepthStencil> state) {
    if (Recorder* const tape = tape_) {
        tape->SetDepthStencil(state);
        return;
    }
    if (state_->recorder != nullptr) return;
    state_->render.depth_stencil = std::move(state);
    state_->render.dirty |= kDirtyDepthStencil;
}

void CommandBuffer::SetRenderPipeline(void* handle, Lookup<RenderPipeline> lookup) {
    if (Recorder* const tape = tape_) {
        tape->SetRenderPipeline(handle, lookup);
        return;
    }
    if (state_->recorder != nullptr) return;
    std::shared_ptr<RenderPipeline> keep;
    SetRenderPipeline(lookup(handle, keep));
}

void CommandBuffer::SetDepthStencil(void* handle, Lookup<const DepthStencil> lookup) {
    if (Recorder* const tape = tape_) {
        tape->SetDepthStencil(handle, lookup);
        return;
    }
    if (state_->recorder != nullptr) return;
    std::shared_ptr<const DepthStencil> keep;
    SetDepthStencil(lookup(handle, keep));
}

void CommandBuffer::SetViewport(const Viewport& viewport) {
    if (Recorder* const tape = tape_) {
        tape->SetViewport(viewport);
        return;
    }
    if (state_->recorder != nullptr) return;
    const PassState& pass = *state_->pass_state;
    const double sx = pass.asked.width == pass.area.width ? 1.0 : double(pass.area.width) / pass.asked.width;
    const double sy = pass.asked.height == pass.area.height ? 1.0 : double(pass.area.height) / pass.asked.height;
    state_->render.viewport = {viewport.x * sx,      viewport.y * sy, viewport.width * sx,
                               viewport.height * sy, viewport.near,   viewport.far};
    state_->render.dirty |= kDirtyViewport;
}

void CommandBuffer::SetScissor(std::uint64_t x, std::uint64_t y, std::uint64_t width, std::uint64_t height) {
    if (Recorder* const tape = tape_) {
        tape->SetScissor(x, y, width, height);
        return;
    }
    if (state_->recorder != nullptr) return;
    // Metal refuses a rectangle outside the render target; Vulkan must not
    // be given one.
    const PassState& pass = *state_->pass_state;
    const VkExtent2D area = pass.area;
    if (pass.asked.width != area.width || pass.asked.height != area.height) {
        // Outward, so no edge row or column is cut.
        const auto scale = [](std::uint64_t value, std::uint32_t asked, std::uint32_t made, bool up) {
            const std::uint64_t scaled = value * made;
            return asked == 0 ? value : (up ? (scaled + asked - 1) : scaled) / asked;
        };
        const std::uint64_t right = scale(x + width, pass.asked.width, area.width, true);
        const std::uint64_t bottom = scale(y + height, pass.asked.height, area.height, true);
        x = scale(x, pass.asked.width, area.width, false);
        y = scale(y, pass.asked.height, area.height, false);
        width = right - x;
        height = bottom - y;
    }
    const auto left = static_cast<std::uint32_t>(std::min<std::uint64_t>(x, area.width));
    const auto top = static_cast<std::uint32_t>(std::min<std::uint64_t>(y, area.height));
    state_->render.scissor = {
        {static_cast<std::int32_t>(left), static_cast<std::int32_t>(top)},
        {static_cast<std::uint32_t>(std::min<std::uint64_t>(width, area.width - left)),
         static_cast<std::uint32_t>(std::min<std::uint64_t>(height, area.height - top))}};
    state_->render.dirty |= kDirtyScissor;
}

void CommandBuffer::SetCullMode(std::uint64_t mode) {
    if (Recorder* const tape = tape_) {
        tape->SetWhole(Op::kSetCull, mode);
        return;
    }
    if (state_->recorder != nullptr) return;
    state_->render.cull = mode;
    state_->render.dirty |= kDirtyRaster;
}

void CommandBuffer::SetFrontFacing(std::uint64_t winding) {
    if (Recorder* const tape = tape_) {
        tape->SetWhole(Op::kSetWinding, winding);
        return;
    }
    if (state_->recorder != nullptr) return;
    state_->render.winding = winding;
    state_->render.dirty |= kDirtyRaster;
}

void CommandBuffer::SetDepthBias(float bias, float slope_scale, float clamp) {
    if (Recorder* const tape = tape_) {
        tape->SetDepthBias(bias, slope_scale, clamp);
        return;
    }
    if (state_->recorder != nullptr) return;
    RenderState& render = state_->render;
    render.depth_bias = bias;
    render.slope_scale = slope_scale;
    render.bias_clamp = clamp;
    render.dirty |= kDirtyRaster;
}

void CommandBuffer::SetDepthClamp(bool clamp) {
    if (Recorder* const tape = tape_) {
        tape->SetWhole(Op::kSetDepthClamp, clamp ? 1 : 0);
        return;
    }
    if (state_->recorder != nullptr) return;
    state_->render.depth_clamp = clamp;
}

void CommandBuffer::SetWireframe(bool wireframe) {
    if (Recorder* const tape = tape_) {
        tape->SetWhole(Op::kSetWireframe, wireframe ? 1 : 0);
        return;
    }
    if (state_->recorder != nullptr) return;
    state_->render.wireframe = wireframe;
}

void CommandBuffer::SetStencilReference(std::uint32_t reference) {
    if (Recorder* const tape = tape_) {
        tape->SetWhole(Op::kSetStencilReference, reference);
        return;
    }
    if (state_->recorder != nullptr) return;
    state_->render.stencil_reference = reference;
    state_->render.dirty |= kDirtyStencilReference;
}

std::atomic<std::uint64_t>& DrawCounter() {
    static std::atomic<std::uint64_t> draws{0};
    return draws;
}

Result<VkCommandBuffer> CommandBuffer::PrepareDraw(Primitive primitive, bool again) {
    State& state = *state_;
    RenderState& render = state.render;
    PassState& pass = *state.pass_state;
    if (!again) {
        DrawCounter().fetch_add(1, std::memory_order_relaxed);
        ++state.counts.draws;
    }
    if (state.committed || !state.in_pass) return fail("a draw needs a render pass");
    if (render.pipeline == nullptr) return fail("a draw needs a render pipeline");
    if (pass.color_count == 0 && !again) ++state.counts.depth_draws;
    if (primitive > Primitive::kTriangleStrip) return fail("a draw names a primitive Metal does not have");
    const RenderVariant variant{primitive, render.wireframe, render.depth_clamp};
    const RenderVariant& last = render.made_variant;
    if (render.made == VK_NULL_HANDLE || last.primitive != variant.primitive || last.wireframe != variant.wireframe ||
        last.depth_clamp != variant.depth_clamp) {
        NIGHTCAP_TRY(made, render.pipeline->Get(variant));
        render.made = made;
        render.made_variant = variant;
    }
    const VkPipeline pipeline = render.made;
    const VkCommandBuffer commands = state.submission.recording.commands;
    const ShaderLayout& layout = render.pipeline->layout();
    if (((render.dirty / kDirtySets) & kAllSets) != 0) {
        for (const std::uint32_t member : layout.by_set[air::DescriptorSet(air::SlotKind::kTexture)]) {
            const ShaderLayout::Slot& slot = layout.slots[member];
            const std::shared_ptr<Texture>& texture =
                (*state.bindings)[static_cast<std::size_t>(slot.stage)].textures[slot.index];
            if (texture == nullptr || texture->is_drawable()) continue;
            const VkImageLayout wanted = ShaderImageLayout(*texture);
            if (state.LayoutOf(*texture) == wanted) continue;
            if (std::find(pass.targets.begin(), pass.targets.end(), texture.get()) != pass.targets.end()) continue;
            if (pass.rendering) {
                state.StopRendering();
                ++state.counts.splits;
            }
            state.Transition(commands, *texture, wanted);
            state.Touch(texture);
        }
    }
    if (!pass.rendering) NIGHTCAP_TRY_VOID(state.BeginRendering());
    if (state.trace.on() && !again) {
        state.trace.Draw(render.pipeline.get(), render.viewport, render.scissor, render.depth_stencil.get());
    }

    const StageBindings& vertex = (*state.bindings)[static_cast<std::size_t>(air::Stage::kVertex)];
    if (PassScene& scene = state.scene; scene.color != nullptr && !again) {
        ++scene.draws;
        const Viewport& v = render.viewport;
        // Only a viewport in the top-left corner is the render scale's.
        const VkExtent2D drawn =
            v.x == 0.0 && v.y == 0.0
                ? VkExtent2D{static_cast<std::uint32_t>(std::lround(v.width)), static_cast<std::uint32_t>(std::lround(v.height))}
                : scene.area;
        scene.drawn = {std::max(scene.drawn.width, drawn.width), std::max(scene.drawn.height, drawn.height)};
        if (scene.depth != nullptr && !scene.camera) {
            scene.camera = ReadCamera(*render.pipeline, vertex, scene.camera_miss);
        }
    }
    if (const std::optional<std::uint32_t> bloom = render.pipeline->bloom_params_slot(); bloom && !again) {
        ScaleBloom((*state.bindings)[static_cast<std::size_t>(air::Stage::kFragment)], *bloom);
    }
    if (const std::optional<std::uint32_t> ao = render.pipeline->ao_steps_slot(); ao && !again) {
        const StageBindings& fragment = (*state.bindings)[static_cast<std::size_t>(air::Stage::kFragment)];
        constexpr std::size_t kInputs = 16;
        std::array<AoSize, kInputs + 1> sizes{};
        std::size_t count = 0;
        if (pass.asked.width != pass.area.width || pass.asked.height != pass.area.height) {
            sizes[count++] = {pass.asked, pass.area};
        }
        for (std::size_t slot = 0; slot < kInputs; ++slot) {
            const Texture* const input = fragment.textures[slot].get();
            if (input == nullptr || !input->scaled()) continue;
            sizes[count++] = {
                {input->asked().width, input->asked().height}, {input->descriptor().width, input->descriptor().height}};
        }
        ScaleAoSteps(fragment, *ao, {sizes.data(), count});
    }
    const std::uint32_t fetched = render.pipeline->vertex_buffers();
    if ((render.dirty & kDirtyVertexBuffers) != 0) {
        for (std::uint32_t left = fetched; left != 0; left &= left - 1) {
            const auto slot = static_cast<std::uint32_t>(std::countr_zero(left));
            if (vertex.buffers[slot].buffer == nullptr) {
                return fail("the pipeline's vertices are in buffer " + std::to_string(slot) +
                            ", which has nothing bound");
            }
        }
    }
    EmittedState& emitted = *state.emitted_state;
    EncodeCounts& counts = state.counts;
    std::uint32_t scaled_textures = 0;
    std::array<float, 2> texture_scale{1.0F, 1.0F};
    if (layout.position_scale) {
        const StageBindings& fragment = (*state.bindings)[static_cast<std::size_t>(air::Stage::kFragment)];
        for (std::uint32_t left = layout.fragment_textures; left != 0; left &= left - 1) {
            const auto slot = static_cast<std::uint32_t>(std::countr_zero(left));
            const Texture* const texture = fragment.textures[slot].get();
            if (texture == nullptr || !texture->scaled()) continue;
            scaled_textures |= 1U << slot;
            texture_scale = {
                static_cast<float>(texture->descriptor().width) / static_cast<float>(texture->asked().width),
                static_cast<float>(texture->descriptor().height) / static_cast<float>(texture->asked().height)};
        }
    }
    const ShaderResources resources{
        .device = state.device->vulkan().device(),
        .commands = commands,
        .bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .layout = &layout,
        .render_owner = &render.pipeline,
        .bindings = state.bindings.get(),
        .cache = state.cache,
        .local = &DescriptorCache::ThisThread(),
        .submission = state.id,
        .keep = &state.submission.keep,
        .textures = &pass.reads,
        .bound = &emitted.sets,
        .counts = &counts,
        .copies = &state.copies,
        .mip_bias = state.scene.mip_bias,
        .position_scale = PositionScale(pass),
        .scaled_textures = scaled_textures,
        .texture_scale = texture_scale};
    if (layout.position_scale && (resources.position_scale != render.position_scale ||
                                  scaled_textures != render.scaled_textures || texture_scale != render.texture_scale)) {
        render.dirty |= kDirtyOffsets;
    }
    const std::uint64_t buffer_binds = counts.buffer_set_binds;
    NIGHTCAP_TRY_VOID(BindSets(resources, (render.dirty / kDirtySets) & kAllSets));
    if ((render.dirty & kDirtyOffsets) != 0) {
        const std::uint64_t pushes = counts.pushes;
        NIGHTCAP_TRY_VOID(PushBufferOffsets(resources));
        if (layout.position_scale) {
            render.position_scale = resources.position_scale;
            render.scaled_textures = scaled_textures;
            render.texture_scale = texture_scale;
        }
        if (counts.pushes != pushes && counts.buffer_set_binds != buffer_binds) ++counts.pushes_with_buffer_set;
    }

    if (pipeline != emitted.pipeline) {
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        state.submission.keep.push_back(render.pipeline);
        emitted.pipeline = pipeline;
    }
    if (emitted.topology != primitive) {
        vkCmdSetPrimitiveTopology(commands, Topology(primitive));
        // Metal's strips restart at the highest index, always.
        const bool strip = primitive == Primitive::kLineStrip || primitive == Primitive::kTriangleStrip;
        vkCmdSetPrimitiveRestartEnable(commands, strip ? VK_TRUE : VK_FALSE);
        emitted.topology = primitive;
    }
    if ((render.dirty & kDirtyViewport) != 0) {
        // Upside down: the shaders keep Metal's clip space, whose y points up.
        const Viewport& v = render.viewport;
        VkViewport viewport{static_cast<float>(v.x),     static_cast<float>(v.y + v.height),
                            static_cast<float>(v.width), -static_cast<float>(v.height),
                            static_cast<float>(v.near),  static_cast<float>(v.far)};
        // The upscaler's jitter, on the render scale's top-left viewports only;
        // anti-aliasing at full size jitters full-size ones too, off the screen:
        // menus drawn on it after the resolve would shake.
        const PassScene& scene = state_->scene;
        const bool part = v.width < scene.area.width || v.height < scene.area.height;
        const bool whole = v.width == scene.area.width && v.height == scene.area.height && scene.color != nullptr &&
                           !scene.color->is_drawable();
        if (scene.jitter && v.x == 0.0 && v.y == 0.0 && (part || (whole && SceneAntiAliasing()))) {
            viewport.x += (*scene.jitter)[0];
            viewport.y += (*scene.jitter)[1];
        }
        if (Changed(emitted.viewport, viewport, counts)) vkCmdSetViewport(commands, 0, 1, &viewport);
    }
    if ((render.dirty & kDirtyScissor) != 0 && Changed(emitted.scissor, render.scissor, counts)) {
        vkCmdSetScissor(commands, 0, 1, &render.scissor);
    }
    if ((render.dirty & kDirtyRaster) != 0) {
        // MTLCullMode counts as Vulkan's does; MTLWinding has clockwise first.
        const auto cull = static_cast<VkCullModeFlags>(std::min<std::uint64_t>(render.cull, 2));
        if (Changed(emitted.cull, std::uint32_t{cull}, counts)) vkCmdSetCullMode(commands, cull);
        const VkFrontFace front = render.winding == 0 ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
        if (Changed(emitted.front_face, static_cast<std::uint32_t>(front), counts)) vkCmdSetFrontFace(commands, front);
        const bool biased = render.depth_bias != 0.0F || render.slope_scale != 0.0F;
        const bool clamps = state.device->vulkan().features().depthBiasClamp == VK_TRUE;
        if (Changed(emitted.bias_enable, std::uint32_t{biased}, counts)) {
            vkCmdSetDepthBiasEnable(commands, biased ? VK_TRUE : VK_FALSE);
        }
        const std::array<float, 3> bias{render.depth_bias, clamps ? render.bias_clamp : 0.0F, render.slope_scale};
        if (Changed(emitted.bias, bias, counts)) vkCmdSetDepthBias(commands, bias[0], bias[1], bias[2]);
    }
    if ((render.dirty & kDirtyDepthStencil) != 0) {
        SetDepthStencilState(commands, render.depth_stencil != nullptr ? *render.depth_stencil : DepthStencil{}, pass,
                             emitted, counts);
    }
    if ((render.dirty & kDirtyStencilReference) != 0 &&
        Changed(emitted.stencil_reference, render.stencil_reference, counts)) {
        vkCmdSetStencilReference(commands, VK_STENCIL_FACE_FRONT_AND_BACK, render.stencil_reference);
    }
    if ((render.dirty & kDirtyVertexBuffers) != 0) {
        for (std::uint32_t left = fetched; left != 0; left &= left - 1) {
            const auto slot = static_cast<std::uint32_t>(std::countr_zero(left));
            const StageBindings::BufferBinding& binding = vertex.buffers[slot];
            const VkBuffer handle = binding.buffer->handle();
            const std::array<std::uint64_t, 2> now{reinterpret_cast<std::uint64_t>(handle), binding.offset};
            if (!Changed(emitted.vertex[slot], now, counts)) continue;
            vkCmdBindVertexBuffers(commands, slot, 1, &handle, &binding.offset);
            state.copies.Use(*binding.buffer, false);
            if (binding.buffer->FirstUseBy(state.id)) state.submission.keep.push_back(binding.buffer);
        }
    }
    render.dirty = 0;
    return commands;
}

Result<void> CommandBuffer::Draw(Primitive primitive, std::uint32_t first, std::uint32_t count, std::uint32_t instances,
                                 std::uint32_t base_instance) {
    if (count == 0 || instances == 0) return {};
    if (Recorder* const tape = state_->recorder.get()) {
        if (state_->committed || !state_->in_pass) return fail("a draw needs a render pass");
        tape->Draw(primitive, first, count, instances, base_instance);
        return {};
    }
    if (state_->pass_state->skip_pass) return {};
    if (ShouldSkipDraw(state_->render.pipeline.get())) return {};
    NIGHTCAP_TRY_VOID(CaptureSolidScene());
    NIGHTCAP_TRY(commands, PrepareDraw(primitive));
    NIGHTCAP_TRY(replaced, UpscaleScene(commands, primitive));
    vkCmdDraw(commands, count, instances, first, base_instance);
    if (replaced != nullptr) {
        SetTexture(air::Stage::kFragment, 0, replaced);
        NIGHTCAP_TRY_VOID(CapturePure3dScene(commands));
    }
    return {};
}

Result<void> CommandBuffer::DrawIndexed(Primitive primitive, std::uint32_t count, bool wide, void* indices,
                                        Lookup<Buffer> lookup, std::uint64_t offset, std::uint32_t instances,
                                        std::int32_t base_vertex, std::uint32_t base_instance) {
    if (count == 0 || instances == 0) return {};
    if (Recorder* const tape = state_->recorder.get()) {
        if (state_->committed || !state_->in_pass) return fail("a draw needs a render pass");
        tape->DrawIndexed(primitive, count, wide, indices, lookup, offset, instances, base_vertex, base_instance);
        return {};
    }
    std::shared_ptr<Buffer> keep;
    return DrawIndexed(primitive, count, wide, lookup(indices, keep), offset, instances, base_vertex, base_instance);
}

Result<void> CommandBuffer::DrawIndexed(Primitive primitive, std::uint32_t count, bool wide,
                                        const std::shared_ptr<Buffer>& indices, std::uint64_t offset,
                                        std::uint32_t instances, std::int32_t base_vertex,
                                        std::uint32_t base_instance) {
    if (count == 0 || instances == 0) return {};
    if (Recorder* const tape = state_->recorder.get()) {
        if (state_->committed || !state_->in_pass) return fail("a draw needs a render pass");
        tape->DrawIndexed(primitive, count, wide, indices, offset, instances, base_vertex, base_instance);
        return {};
    }
    if (state_->pass_state->skip_pass) return {};
    const std::uint64_t bytes = std::uint64_t{count} * (wide ? 4 : 2);
    if (indices == nullptr || offset > indices->length() || bytes > indices->length() - offset) {
        return fail("a draw's indices are outside its index buffer");
    }
    if (ShouldSkipDraw(state_->render.pipeline.get())) return {};
    NIGHTCAP_TRY_VOID(CaptureSolidScene());
    NIGHTCAP_TRY(commands, PrepareDraw(primitive));
    NIGHTCAP_TRY(replaced, UpscaleScene(commands, primitive));
    const VkIndexType type = wide ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
    const std::array<std::uint64_t, 3> now{
        reinterpret_cast<std::uint64_t>(indices->handle()), offset, static_cast<std::uint64_t>(type)};
    if (Changed(state_->emitted_state->index, now, state_->counts)) {
        vkCmdBindIndexBuffer(commands, indices->handle(), offset, type);
        state_->copies.Use(*indices, false);
        if (indices->FirstUseBy(state_->id)) state_->submission.keep.push_back(indices);
    }
    vkCmdDrawIndexed(commands, count, instances, 0, base_vertex, base_instance);
    if (replaced != nullptr) {
        SetTexture(air::Stage::kFragment, 0, replaced);
        NIGHTCAP_TRY_VOID(CapturePure3dScene(commands));
    }
    return {};
}

Result<void> CommandBuffer::Dispatch(std::shared_ptr<ComputePipeline> pipeline,
                                     const std::array<std::uint32_t, 3>& asked_groups,
                                     const std::array<std::uint32_t, 3>& threads_per_group) {
    std::array<std::uint32_t, 3> groups = asked_groups;
    State& state = *state_;
    if (state.committed || state.in_pass) return fail("the command buffer cannot dispatch now");
    if (pipeline == nullptr) return fail("a dispatch needs a compute pipeline");
    const auto zero = [](const std::array<std::uint32_t, 3>& size) {
        return size[0] == 0 || size[1] == 0 || size[2] == 0;
    };
    if (zero(threads_per_group)) return fail("a dispatch needs threads in its threadgroups");
    if (zero(groups)) return {};
    if (Recorder* const tape = state.recorder.get()) {
        tape->Call("dispatchThreadgroups",
                   [pipeline = std::move(pipeline), groups, threads_per_group](CommandBuffer& to) {
                       return to.Dispatch(pipeline, groups, threads_per_group);
                   });
        return {};
    }
    if (pipeline->ao_slots() && GetHd530Mods().ao_off) {
        static std::atomic<bool> told_ao_cs_off{false};
        if (!told_ao_cs_off.exchange(true)) std::fprintf(stderr, "[nightcap-mod] AO compute upsampler disabled\n");
        return {};
    }
    NIGHTCAP_TRY(made, pipeline->Get(threads_per_group));
    const State::Held held = state.HoldDrawables();
    if (!held.live) return fail(kDrawableGone);
    if (const std::optional<std::array<std::uint32_t, 2>> ao = pipeline->ao_slots(); ao && state.bindings != nullptr) {
        const StageBindings& kernel = (*state.bindings)[static_cast<std::size_t>(air::Stage::kKernel)];
        if (const Texture* const output = kernel.textures[(*ao)[1]].get(); output != nullptr && output->scaled()) {
            const VkExtent2D asked = output->asked();
            const VkExtent2D image{output->descriptor().width, output->descriptor().height};
            ScaleAoSize(kernel, (*ao)[0], asked, image);
            groups = ScaledGroups(groups, threads_per_group, asked, image);
            static std::atomic<bool> told{false};
            if (!told.exchange(true)) {
                std::fprintf(stderr, "[upscale] the AO upsampler writes %ux%u for %ux%u: its positions follow\n",
                             image.width, image.height, asked.width, asked.height);
            }
        }
    }

    const VkCommandBuffer commands = state.submission.recording.commands;
    state.FlushCopies();
    TextureReads textures;
    const ShaderResources resources{
        .device = state.device->vulkan().device(),
        .commands = commands,
        .bind_point = VK_PIPELINE_BIND_POINT_COMPUTE,
        .layout = &pipeline->layout(),
        .compute_owner = &pipeline,
        .bindings = state.bindings.get(),
        .cache = state.cache,
        .local = &DescriptorCache::ThisThread(),
        .submission = state.id,
        .keep = &state.submission.keep,
        .textures = &textures,
        .counts = &state.counts,
        .copies = &state.copies};
    NIGHTCAP_TRY_VOID(BindSets(resources, kAllSets));
    NIGHTCAP_TRY_VOID(PushBufferOffsets(resources));
    std::string traced;
    if (state.trace.on()) {
        traced = "dispatch " + std::to_string(groups[0]) + "x" + std::to_string(groups[1]) + "x" +
                 std::to_string(groups[2]) + " textures";
        for (const std::shared_ptr<Texture>& texture : textures.items()) traced += " " + DescribeTexture(texture.get());
    }
    for (std::shared_ptr<Texture>& texture : textures.items()) {
        state.Transition(commands, *texture, ShaderImageLayout(*texture));
        state.Touch(std::move(texture));
    }
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, made);
    if (state.trace.on()) state.trace.Start(commands, state.device->vulkan());
    vkCmdDispatch(commands, groups[0], groups[1], groups[2]);
    Barrier(commands, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    if (state.trace.on()) {
        state.trace.Stop(commands);
        state.trace.Note(std::move(traced));
    }
    state.submission.keep.push_back(std::move(pipeline));
    return {};
}

Result<void> CommandBuffer::CopyTextureToTexture(std::shared_ptr<Texture> source, const TextureRegion& region,
                                                 std::shared_ptr<Texture> target, const TextureRegion& target_origin) {
    State& state = *state_;
    if (state.committed || state.in_pass) return fail("the command buffer cannot copy now");
    if (source == nullptr || target == nullptr || source == target) return fail("a copy needs two textures");
    TextureRegion asked_landing = target_origin;
    asked_landing.size = region.size;
    const TextureRegion taken = MadeRegion(*source, region);
    const TextureRegion landing = MadeRegion(*target, asked_landing);
    NIGHTCAP_TRY(from, RegionFits(*source, taken));
    NIGHTCAP_TRY(to, RegionFits(*target, landing));
    // One side drawn below full size: the texels must be resampled.
    const bool resample = from.width != to.width || from.height != to.height;
    if (resample && source->descriptor().sample_count > 1) {
        return fail("a multisampled copy between textures of different scales cannot be resampled");
    }
    if (source->format().block_bytes != target->format().block_bytes ||
        source->format().aspects != target->format().aspects ||
        source->descriptor().sample_count != target->descriptor().sample_count) {
        return fail("the copy's textures hold different kinds of texel");
    }
    // A blit converts texel values, so only a copy between textures of one format
    // keeps Metal's bits, and only a format that can be filtered may be filtered.
    VkFilter filter = VK_FILTER_NEAREST;
    if (resample) {
        if (source->format().format != target->format().format) {
            return fail("a copy between textures of different formats and scales cannot be resampled");
        }
        VkFormatProperties features{};
        vkGetPhysicalDeviceFormatProperties(state.device->vulkan().physical_device(), source->format().format,
                                            &features);
        constexpr VkFormatFeatureFlags kBlit = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
        if ((features.optimalTilingFeatures & kBlit) != kBlit) {
            return fail("the device cannot resample this texture format for a copy between scales");
        }
        if (source->format().aspects == VK_IMAGE_ASPECT_COLOR_BIT &&
            (features.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0) {
            filter = VK_FILTER_LINEAR;
        }
    }
    if (Recorder* const tape = state.recorder.get()) {
        tape->Call("copyFromTexture:toTexture:", [source = std::move(source), region, target = std::move(target),
                                                  target_origin](CommandBuffer& direct) {
            return direct.CopyTextureToTexture(source, region, target, target_origin);
        });
        return {};
    }
    if (state.LayoutOf(*source) == VK_IMAGE_LAYOUT_UNDEFINED) return fail("the texture has no contents to copy");
    const State::Held held = state.HoldDrawables();
    if (!held.live) return fail(kDrawableGone);
    const VkCommandBuffer commands = state.submission.recording.commands;
    state.Transition(commands, *source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    state.Transition(commands, *target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageCopy copy{};
    copy.srcSubresource = {source->format().aspects, taken.level, taken.slice, 1};
    copy.srcOffset = taken.origin;
    copy.dstSubresource = {target->format().aspects, landing.level, landing.slice, 1};
    copy.dstOffset = landing.origin;
    copy.extent = {std::min(from.width, to.width), std::min(from.height, to.height), region.size.depth};
    if (state.trace.on()) state.trace.Start(commands, state.device->vulkan());
    if (resample) {
        const auto corner = [](VkOffset3D origin, VkExtent3D size) {
            return VkOffset3D{
                origin.x + static_cast<std::int32_t>(size.width), origin.y + static_cast<std::int32_t>(size.height),
                origin.z + static_cast<std::int32_t>(size.depth)};
        };
        VkImageBlit blit{};
        blit.srcSubresource = copy.srcSubresource;
        blit.srcOffsets[0] = taken.origin;
        blit.srcOffsets[1] = corner(taken.origin, {from.width, from.height, region.size.depth});
        blit.dstSubresource = copy.dstSubresource;
        blit.dstOffsets[0] = landing.origin;
        blit.dstOffsets[1] = corner(landing.origin, {to.width, to.height, region.size.depth});
        vkCmdBlitImage(commands, source->image(), state.LayoutOf(*source), target->image(), state.LayoutOf(*target), 1,
                       &blit, filter);
    } else {
        vkCmdCopyImage(commands, source->image(), state.LayoutOf(*source), target->image(), state.LayoutOf(*target), 1,
                       &copy);
    }
    if (state.trace.on()) {
        state.trace.Stop(commands);
        state.trace.Note("copy " + DescribeTexture(source.get()) + " -> " + DescribeTexture(target.get()) + " " +
                         std::to_string(copy.extent.width) + "x" + std::to_string(copy.extent.height));
    }
    state.Touch(std::move(source));
    state.Touch(std::move(target));
    return {};
}

Result<void> CommandBuffer::GenerateMipmaps(std::shared_ptr<Texture> texture) {
    State& state = *state_;
    if (state.committed || state.in_pass) return fail("the command buffer cannot make mipmaps now");
    if (texture == nullptr || texture->is_drawable()) return fail("mipmaps need a texture that is not a drawable's");
    const PixelFormat& format = texture->format();
    // Vulkan filters neither compressed blocks nor depth.
    if (format.block_width != 1 || format.aspects != VK_IMAGE_ASPECT_COLOR_BIT) {
        return fail("the texture's format cannot be filtered into mipmaps");
    }
    if (Recorder* const tape = state.recorder.get()) {
        tape->Call("generateMipmapsForTexture",
                   [texture = std::move(texture)](CommandBuffer& to) { return to.GenerateMipmaps(texture); });
        return {};
    }
    if (state.LayoutOf(*texture) == VK_IMAGE_LAYOUT_UNDEFINED) return {};
    const State::Held held = state.HoldDrawables();
    if (!held.live) return fail(kDrawableGone);
    const VkCommandBuffer commands = state.submission.recording.commands;
    // Every level stays in one layout, which serves both ends of a copy.
    state.Transition(commands, *texture, VK_IMAGE_LAYOUT_GENERAL);
    const auto corner = [](VkExtent3D extent) {
        return VkOffset3D{
            static_cast<std::int32_t>(extent.width), static_cast<std::int32_t>(extent.height),
            static_cast<std::int32_t>(extent.depth)};
    };
    for (std::uint32_t level = 1; level < texture->descriptor().mip_levels; ++level) {
        VkImageBlit blit{};
        blit.srcSubresource = {format.aspects, level - 1, 0, texture->layers()};
        blit.srcOffsets[1] = corner(texture->LevelExtent(level - 1));
        blit.dstSubresource = {format.aspects, level, 0, texture->layers()};
        blit.dstOffsets[1] = corner(texture->LevelExtent(level));
        vkCmdBlitImage(commands, texture->image(), VK_IMAGE_LAYOUT_GENERAL, texture->image(), VK_IMAGE_LAYOUT_GENERAL,
                       1, &blit, VK_FILTER_LINEAR);
        Barrier(commands, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    }
    state.Touch(std::move(texture));
    return {};
}

}  // namespace nightcap::metal
