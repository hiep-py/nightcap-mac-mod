// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_METAL_PIPELINE_H_
#define NIGHTCAP_METAL_PIPELINE_H_

#include <vulkan/vulkan.h>

#include <array>
#include <bitset>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "nightcap/base/result.h"
#include "nightcap/metal/device.h"
#include "nightcap/metal/shader.h"

namespace nightcap::metal {

inline constexpr std::size_t kBufferSlots = 31;
inline constexpr std::size_t kTextureSlots = 128;
inline constexpr std::size_t kSamplerSlots = 16;
inline constexpr std::size_t kVertexAttributes = 31;
inline constexpr std::size_t kColorTargets = 8;

// Values are Metal's throughout: MTLSamplerMinMagFilter, MTLSamplerMipFilter,
// MTLSamplerAddressMode, MTLCompareFunction.
struct SamplerDescriptor {
    std::uint64_t min_filter = 0;
    std::uint64_t mag_filter = 0;
    std::uint64_t mip_filter = 0;
    std::uint64_t address_s = 0;
    std::uint64_t address_t = 0;
    std::uint64_t address_r = 0;
    std::uint64_t max_anisotropy = 1;
    float lod_min = 0.0F;
    float lod_max = 3.4028235e38F;
    std::uint64_t compare = 0;
};

class Sampler final {
public:
    static Result<std::unique_ptr<Sampler>> Create(std::shared_ptr<Device> device, const SamplerDescriptor& descriptor);
    ~Sampler();
    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    VkSampler handle() const { return sampler_; }
    // This sampler with its mip level moved by `bias`, made on first use; the
    // plain one when the bias is 0 or the sampler has no mipmaps to move to.
    VkSampler Biased(float bias);

private:
    Sampler() = default;
    std::shared_ptr<Device> device_;
    VkSamplerCreateInfo info_{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    std::mutex biased_lock_;
    // Kept until the sampler goes: a command buffer may still use an old one.
    std::vector<std::pair<float, VkSampler>> biased_;
};

struct StencilFace {
    std::uint64_t compare = 7;
    std::uint64_t stencil_fail = 0;
    std::uint64_t depth_fail = 0;
    std::uint64_t pass = 0;
    std::uint32_t read_mask = 0xFFFFFFFF;
    std::uint32_t write_mask = 0xFFFFFFFF;
};

// MTLDepthStencilState. No stencil face is no stencil test.
struct DepthStencil {
    std::uint64_t depth_compare = 7;
    bool depth_write = false;
    std::optional<StencilFace> front;
    std::optional<StencilFace> back;
};

struct ShaderLayout {
    struct Slot {
        air::Stage stage = air::Stage::kVertex;
        air::SlotKind kind = air::SlotKind::kBuffer;
        std::uint32_t index = 0;
        std::uint32_t binding = 0;
        bool storage = false;
        std::uint32_t push_offset = 0;
    };
    ~ShaderLayout();

    std::shared_ptr<Device> device;
    std::vector<Slot> slots;
    std::array<std::vector<std::uint32_t>, 3> by_set;
    std::array<std::array<std::bitset<kTextureSlots>, 3>, 3> reads;
    std::array<VkDescriptorSetLayout, 3> sets{};

    bool Reads(air::Stage stage, air::SlotKind kind, std::uint64_t index) const {
        return index < kTextureSlots &&
               reads[static_cast<std::size_t>(stage)][static_cast<std::size_t>(kind)].test(index);
    }
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderStageFlags push_stages = 0;
    std::uint32_t push_bytes = 0;
    // The fragment shader reads its position, scaled by air::kPositionScalePushConstant.
    bool position_scale = false;
    // With position_scale: the fragment texture slots below air::kMostScaledTextureSlots it reads.
    std::uint32_t fragment_textures = 0;
};

struct ColorTarget {
    std::uint64_t pixel_format = 0;
    bool blending = false;
    std::uint64_t source_rgb = 1;
    std::uint64_t destination_rgb = 0;
    std::uint64_t source_alpha = 1;
    std::uint64_t destination_alpha = 0;
    std::uint64_t rgb_operation = 0;
    std::uint64_t alpha_operation = 0;
    // MTLColorWriteMask: red 8, green 4, blue 2, alpha 1.
    std::uint64_t write_mask = 0xF;
};

struct VertexAttribute {
    // MTLVertexFormat; 0 is no attribute.
    std::uint64_t format = 0;
    std::uint32_t offset = 0;
    std::uint32_t buffer_index = 0;
};

struct VertexLayout {
    std::uint32_t stride = 0;
    // MTLVertexStepFunction: 0 constant, 1 per vertex, 2 per instance.
    std::uint64_t step_function = 1;
};

struct RenderPipelineDescriptor {
    std::string label;
    std::shared_ptr<Function> vertex;
    std::shared_ptr<Function> fragment;
    std::array<ColorTarget, kColorTargets> colors;
    std::uint64_t depth_format = 0;
    std::uint64_t stencil_format = 0;
    std::uint32_t sample_count = 1;
    bool alpha_to_coverage = false;
    std::array<VertexAttribute, kVertexAttributes> attributes;
    std::array<VertexLayout, kBufferSlots> layouts;
};

enum class Primitive : std::uint64_t { kPoint = 0, kLine = 1, kLineStrip = 2, kTriangle = 3, kTriangleStrip = 4 };

// What Vulkan 1.3 fixes when a pipeline is made and Metal sets while
// encoding. A pipeline is made for each combination that is drawn with.
struct RenderVariant {
    Primitive primitive = Primitive::kTriangle;
    bool wireframe = false;
    bool depth_clamp = false;
};

class RenderPipeline final {
public:
    // Fails for functions that do not translate, a stage in the wrong place,
    // or a format Vulkan lacks.
    static Result<std::unique_ptr<RenderPipeline>> Create(std::shared_ptr<Device> device,
                                                          const RenderPipelineDescriptor& descriptor);
    ~RenderPipeline();
    RenderPipeline(const RenderPipeline&) = delete;
    RenderPipeline& operator=(const RenderPipeline&) = delete;

    const ShaderLayout& layout() const { return layout_; }
    const RenderPipelineDescriptor& descriptor() const { return descriptor_; }
    std::uint32_t vertex_buffers() const { return vertex_buffers_; }
    // The vertex function's buffer argument at index 0, or null. It lives in
    // the function the descriptor holds.
    const air::Argument* vertex_buffer_zero() const { return vertex_buffer_zero_; }
    // The fragment buffer slot whose bloom settings are changed before each draw.
    std::optional<std::uint32_t> bloom_params_slot() const { return bloom_params_slot_; }
    // The fragment buffer slot whose ambient occlusion texel steps are fitted before each draw.
    std::optional<std::uint32_t> ao_steps_slot() const { return ao_steps_slot_; }
    // SkipFlag bitmask for skippable fragment shaders (AO, SunRays, Clouds, DoF).
    std::uint8_t skip_flags() const { return skip_flags_; }
    Result<VkPipeline> Get(const RenderVariant& variant);
    bool Made(const RenderVariant& variant);

    // Makes the plain triangle variant on a background thread, so the first
    // draw finds it made. A draw that comes first makes it itself, as before.
    static void Warm(std::shared_ptr<RenderPipeline> pipeline);
    // Waits until every pipeline passed to Warm so far is made.
    static void AwaitWarmed();

private:
    RenderPipeline() = default;
    Result<VkPipeline> Make(std::uint32_t key) const;

    RenderPipelineDescriptor descriptor_;
    ShaderLayout layout_;
    VkShaderModule vertex_ = VK_NULL_HANDLE;
    VkShaderModule fragment_ = VK_NULL_HANDLE;
    std::vector<std::uint32_t> vertex_inputs_;
    std::uint32_t vertex_buffers_ = 0;
    const air::Argument* vertex_buffer_zero_ = nullptr;
    std::optional<std::uint32_t> bloom_params_slot_;
    std::optional<std::uint32_t> ao_steps_slot_;
    std::uint8_t skip_flags_ = 0;
    std::array<VkFormat, kColorTargets> color_formats_{};
    VkFormat depth_format_ = VK_FORMAT_UNDEFINED;
    VkFormat stencil_format_ = VK_FORMAT_UNDEFINED;
    std::mutex lock_;
    std::condition_variable built_;
    std::uint32_t building_ = 0;  // one bit per variant key being made
    std::map<std::uint32_t, VkPipeline> made_;
};

class ComputePipeline final {
public:
    static Result<std::unique_ptr<ComputePipeline>> Create(std::shared_ptr<Device> device,
                                                           std::shared_ptr<Function> function);
    ~ComputePipeline();
    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;

    const ShaderLayout& layout() const { return layout_; }
    // Metal sizes the threadgroup at each dispatch; Vulkan in the pipeline.
    Result<VkPipeline> Get(const std::array<std::uint32_t, 3>& threads_per_group);
    // The AO upsampler's constants and output slots, whose sizes follow the render scale.
    std::optional<std::array<std::uint32_t, 2>> ao_slots() const { return ao_slots_; }

private:
    ComputePipeline() = default;

    std::shared_ptr<Function> function_;
    ShaderLayout layout_;
    VkShaderModule module_ = VK_NULL_HANDLE;
    std::optional<std::array<std::uint32_t, 2>> ao_slots_;
    std::mutex lock_;
    std::map<std::array<std::uint32_t, 3>, VkPipeline> made_;
};

}

#endif
