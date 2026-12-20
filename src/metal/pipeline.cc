// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nightcap/metal/pipeline.h"

#include <pthread.h>

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <string>
#include <thread>
#include <utility>

#include "ao_scale.h"
#include "bloom_scale.h"
#include "hd530_mods.h"
#include "nightcap/perf/trace.h"
#include "nightcap/metal/pixel_format.h"

namespace nightcap::metal {
namespace {

using graphics::VulkanFail;

VkSamplerAddressMode AddressMode(std::uint64_t mode) {
    switch (mode) {
    case 2: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case 3: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case 4:
    case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    // Mirror-clamp-to-edge (1) is an optional Vulkan feature; the edge is
    // what it shows past one repeat.
    default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

// MTLCompareFunction and MTLStencilOperation count as Vulkan's do.
VkCompareOp CompareOp(std::uint64_t function) {
    return static_cast<VkCompareOp>(std::min<std::uint64_t>(function, VK_COMPARE_OP_ALWAYS));
}

VkShaderStageFlags StageBit(air::Stage stage) {
    const VkShaderStageFlagBits bit = stage == air::Stage::kVertex     ? VK_SHADER_STAGE_VERTEX_BIT
                                      : stage == air::Stage::kFragment ? VK_SHADER_STAGE_FRAGMENT_BIT
                                                                       : VK_SHADER_STAGE_COMPUTE_BIT;
    return static_cast<VkShaderStageFlags>(bit);
}

Result<void> BuildLayout(ShaderLayout& out, std::shared_ptr<Device> device,
                         std::initializer_list<const air::EntryPoint*> entries) {
    out.device = std::move(device);
    const VkDevice vk = out.device->vulkan().device();
    std::array<std::vector<VkDescriptorSetLayoutBinding>, 3> bindings;
    for (const air::EntryPoint* entry : entries) {
        if (entry == nullptr) continue;
        std::uint32_t buffers = 0;
        for (const air::Argument& argument : entry->arguments) {
            using Kind = air::Argument::Kind;
            ShaderLayout::Slot slot;
            slot.stage = entry->stage;
            slot.index = argument.index;
            VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            if (argument.kind == Kind::kBuffer) {
                slot.kind = air::SlotKind::kBuffer;
                slot.push_offset = air::BufferOffsetPushConstant(entry->stage, buffers++);
                out.push_stages |= StageBit(entry->stage);
                out.push_bytes = std::max(out.push_bytes, slot.push_offset + 4);
            } else if (argument.kind == Kind::kTexture) {
                slot.kind = air::SlotKind::kTexture;
                slot.storage = air::IsStorage(argument.access);
                type = slot.storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            } else if (argument.kind == Kind::kSampler) {
                slot.kind = air::SlotKind::kSampler;
                type = VK_DESCRIPTOR_TYPE_SAMPLER;
            } else if (argument.kind == Kind::kPosition && entry->stage == air::Stage::kFragment) {
                out.position_scale = true;
                out.push_stages |= StageBit(entry->stage);
                out.push_bytes = std::max(out.push_bytes, air::kPositionScalePushConstant + 8);
                continue;
            } else {
                continue;
            }
            const std::size_t limit = slot.kind == air::SlotKind::kBuffer    ? kBufferSlots
                                      : slot.kind == air::SlotKind::kTexture ? kTextureSlots
                                                                             : kSamplerSlots;
            if (slot.index >= limit) return fail("a shader reads a slot Metal does not have");
            slot.binding = air::DescriptorBinding(entry->stage, slot.kind, slot.index);
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = slot.binding;
            binding.descriptorType = type;
            binding.descriptorCount = 1;
            binding.stageFlags = StageBit(entry->stage);
            bindings[air::DescriptorSet(slot.kind)].push_back(binding);
            out.by_set[air::DescriptorSet(slot.kind)].push_back(static_cast<std::uint32_t>(out.slots.size()));
            out.reads[static_cast<std::size_t>(slot.stage)][static_cast<std::size_t>(slot.kind)].set(slot.index);
            out.slots.push_back(slot);
        }
    }
    if (out.position_scale) {
        const auto& textures = out.reads[static_cast<std::size_t>(air::Stage::kFragment)]
                                        [static_cast<std::size_t>(air::SlotKind::kTexture)];
        for (std::uint32_t slot = 0; slot < air::kMostScaledTextureSlots; ++slot) {
            if (textures.test(slot)) out.fragment_textures |= 1U << slot;
        }
    }
    for (std::size_t set = 0; set < bindings.size(); ++set) {
        VkDescriptorSetLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        info.bindingCount = static_cast<std::uint32_t>(bindings[set].size());
        info.pBindings = bindings[set].data();
        if (const VkResult result = vkCreateDescriptorSetLayout(vk, &info, nullptr, &out.sets[set]);
            result != VK_SUCCESS) {
            return VulkanFail("vkCreateDescriptorSetLayout", result);
        }
    }
    const VkPushConstantRange range{out.push_stages, 0, out.push_bytes};
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.setLayoutCount = static_cast<std::uint32_t>(out.sets.size());
    info.pSetLayouts = out.sets.data();
    info.pushConstantRangeCount = out.push_bytes == 0 ? 0 : 1;
    info.pPushConstantRanges = &range;
    if (const VkResult result = vkCreatePipelineLayout(vk, &info, nullptr, &out.layout); result != VK_SUCCESS) {
        return VulkanFail("vkCreatePipelineLayout", result);
    }
    return {};
}

// MTLVertexFormat, in its own order from 1.
constexpr VkFormat kVertexFormats[] = {
    VK_FORMAT_UNDEFINED,
    VK_FORMAT_R8G8_UINT,
    VK_FORMAT_R8G8B8_UINT,
    VK_FORMAT_R8G8B8A8_UINT,
    VK_FORMAT_R8G8_SINT,
    VK_FORMAT_R8G8B8_SINT,
    VK_FORMAT_R8G8B8A8_SINT,
    VK_FORMAT_R8G8_UNORM,
    VK_FORMAT_R8G8B8_UNORM,
    VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_R8G8_SNORM,
    VK_FORMAT_R8G8B8_SNORM,
    VK_FORMAT_R8G8B8A8_SNORM,
    VK_FORMAT_R16G16_UINT,
    VK_FORMAT_R16G16B16_UINT,
    VK_FORMAT_R16G16B16A16_UINT,
    VK_FORMAT_R16G16_SINT,
    VK_FORMAT_R16G16B16_SINT,
    VK_FORMAT_R16G16B16A16_SINT,
    VK_FORMAT_R16G16_UNORM,
    VK_FORMAT_R16G16B16_UNORM,
    VK_FORMAT_R16G16B16A16_UNORM,
    VK_FORMAT_R16G16_SNORM,
    VK_FORMAT_R16G16B16_SNORM,
    VK_FORMAT_R16G16B16A16_SNORM,
    VK_FORMAT_R16G16_SFLOAT,
    VK_FORMAT_R16G16B16_SFLOAT,
    VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_R32_SFLOAT,
    VK_FORMAT_R32G32_SFLOAT,
    VK_FORMAT_R32G32B32_SFLOAT,
    VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_R32_SINT,
    VK_FORMAT_R32G32_SINT,
    VK_FORMAT_R32G32B32_SINT,
    VK_FORMAT_R32G32B32A32_SINT,
    VK_FORMAT_R32_UINT,
    VK_FORMAT_R32G32_UINT,
    VK_FORMAT_R32G32B32_UINT,
    VK_FORMAT_R32G32B32A32_UINT,
    VK_FORMAT_A2B10G10R10_SNORM_PACK32,
    VK_FORMAT_A2B10G10R10_UNORM_PACK32,
    VK_FORMAT_B8G8R8A8_UNORM,
    VK_FORMAT_UNDEFINED,
    VK_FORMAT_UNDEFINED,
    VK_FORMAT_R8_UINT,
    VK_FORMAT_R8_SINT,
    VK_FORMAT_R8_UNORM,
    VK_FORMAT_R8_SNORM,
    VK_FORMAT_R16_UINT,
    VK_FORMAT_R16_SINT,
    VK_FORMAT_R16_UNORM,
    VK_FORMAT_R16_SNORM,
    VK_FORMAT_R16_SFLOAT,
    VK_FORMAT_B10G11R11_UFLOAT_PACK32,
    VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
};

// MTLBlendFactor, in its own order; the dual-source factors are left out.
constexpr VkBlendFactor kBlendFactors[] = {
    VK_BLEND_FACTOR_ZERO,
    VK_BLEND_FACTOR_ONE,
    VK_BLEND_FACTOR_SRC_COLOR,
    VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
    VK_BLEND_FACTOR_SRC_ALPHA,
    VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    VK_BLEND_FACTOR_DST_COLOR,
    VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
    VK_BLEND_FACTOR_DST_ALPHA,
    VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
    VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
    VK_BLEND_FACTOR_CONSTANT_COLOR,
    VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
    VK_BLEND_FACTOR_CONSTANT_ALPHA,
    VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
};

template <typename T, std::size_t N>
std::optional<T> Lookup(const T (&table)[N], std::uint64_t index) {
    if (index >= N) return std::nullopt;
    return table[index];
}

Result<VkFormat> AttachmentFormat(std::uint64_t pixel_format, VkImageAspectFlags aspect) {
    if (pixel_format == 0) return VK_FORMAT_UNDEFINED;
    const std::optional<PixelFormat> format = FindPixelFormat(pixel_format);
    if (!format || (format->aspects & aspect) == 0) {
        return fail("a pipeline names attachment format " + std::to_string(pixel_format) + ", which cannot be one");
    }
    return format->format;
}

std::uint32_t VariantKey(const Device& device, const RenderVariant& variant) {
    const VkPhysicalDeviceFeatures& features = device.vulkan().features();
    const std::uint32_t shape = variant.primitive == Primitive::kPoint ? 0
                                : variant.primitive == Primitive::kLine || variant.primitive == Primitive::kLineStrip
                                    ? 1
                                    : 2;
    return shape | (variant.wireframe && features.fillModeNonSolid == VK_TRUE ? 4U : 0U) |
           (variant.depth_clamp && features.depthClamp == VK_TRUE ? 8U : 0U);
}

void DestroyAll(const Device& device, auto& pipelines) {
    for (const auto& [key, pipeline] : pipelines) vkDestroyPipeline(device.vulkan().device(), pipeline, nullptr);
}

// One thread that makes pipelines ahead of their first draw. It is never
// destroyed; at exit it stops and leaves what is still queued unmade.
class Warmer final {
public:
    static Warmer& Get() {
        static auto* const warmer = new Warmer();
        return *warmer;
    }

    void Push(std::shared_ptr<RenderPipeline> pipeline) {
        {
            const std::lock_guard guard(lock_);
            if (stopping_) return;
            queue_.push_back(std::move(pipeline));
            ++pushed_;
        }
        wake_.notify_one();
    }

    void Await() {
        std::unique_lock guard(lock_);
        const std::uint64_t upto = pushed_;
        settled_.wait(guard, [&] { return done_ >= upto || stopping_; });
    }

private:
    Warmer() {
        thread_ = std::thread([this] { Run(); });
        std::atexit([] { Get().Stop(); });
    }

    void Stop() {
        {
            const std::lock_guard guard(lock_);
            stopping_ = true;
        }
        wake_.notify_all();
        settled_.notify_all();
        if (thread_.joinable() && thread_.get_id() != std::this_thread::get_id()) thread_.join();
    }

    void Run() {
        pthread_setname_np(pthread_self(), "nightcap-warm");
        std::unique_lock guard(lock_);
        for (;;) {
            wake_.wait(guard, [&] { return stopping_ || !queue_.empty(); });
            if (stopping_) return;
            std::shared_ptr<RenderPipeline> pipeline = std::move(queue_.front());
            queue_.pop_front();
            guard.unlock();
            // A failure here is the draw's to report; it makes the same call.
            (void)pipeline->Get({});
            pipeline.reset();
            guard.lock();
            ++done_;
            settled_.notify_all();
        }
    }

    std::mutex lock_;
    std::condition_variable wake_;
    std::condition_variable settled_;
    std::deque<std::shared_ptr<RenderPipeline>> queue_;
    std::uint64_t pushed_ = 0;
    std::uint64_t done_ = 0;
    bool stopping_ = false;
    std::thread thread_;
};

}  // namespace

Result<std::unique_ptr<Sampler>> Sampler::Create(std::shared_ptr<Device> device, const SamplerDescriptor& descriptor) {
    std::unique_ptr<Sampler> out(new Sampler());
    out->device_ = std::move(device);
    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.minFilter = descriptor.min_filter == 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    info.magFilter = descriptor.mag_filter == 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    info.mipmapMode = descriptor.mip_filter == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = AddressMode(descriptor.address_s);
    info.addressModeV = AddressMode(descriptor.address_t);
    info.addressModeW = AddressMode(descriptor.address_r);
    info.minLod = descriptor.lod_min;
    // Not mipmapped: Vulkan has no such filter, so the top level is all the
    // sampler may reach.
    info.maxLod = descriptor.mip_filter == 0 ? 0.25F : std::min(descriptor.lod_max, VK_LOD_CLAMP_NONE);
    info.compareEnable = descriptor.compare != 0 ? VK_TRUE : VK_FALSE;
    info.compareOp = CompareOp(descriptor.compare);
    std::uint64_t aniso = descriptor.max_anisotropy;
    if (GetHd530Mods().aniso > 1 && info.compareEnable == VK_FALSE && info.maxLod > 0.25F &&
        info.minFilter == VK_FILTER_LINEAR) {
        aniso = std::max<std::uint64_t>(aniso, static_cast<std::uint64_t>(GetHd530Mods().aniso));
    }
    if (aniso > 1 && out->device_->vulkan().features().samplerAnisotropy == VK_TRUE) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(out->device_->vulkan().physical_device(), &properties);
        info.anisotropyEnable = VK_TRUE;
        info.maxAnisotropy = std::min(static_cast<float>(std::min<std::uint64_t>(aniso, 16)),
                                      properties.limits.maxSamplerAnisotropy);
    }
    info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    if (const VkResult result = vkCreateSampler(out->device_->vulkan().device(), &info, nullptr, &out->sampler_);
        result != VK_SUCCESS) {
        return VulkanFail("vkCreateSampler", result);
    }
    out->info_ = info;
    return out;
}

VkSampler Sampler::Biased(float bias) {
    // A shadow compare or a single level has no finer mipmap to reach.
    if (bias == 0.0F || info_.compareEnable == VK_TRUE || info_.maxLod <= 0.25F) return sampler_;
    const std::lock_guard guard(biased_lock_);
    for (const auto& [made_for, sampler] : biased_) {
        if (made_for == bias) return sampler;
    }
    VkSamplerCreateInfo info = info_;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device_->vulkan().physical_device(), &properties);
    const float limit = properties.limits.maxSamplerLodBias;
    info.mipLodBias = std::clamp(bias, -limit, limit);
    VkSampler sampler = VK_NULL_HANDLE;
    if (vkCreateSampler(device_->vulkan().device(), &info, nullptr, &sampler) != VK_SUCCESS) return sampler_;
    biased_.emplace_back(bias, sampler);
    return sampler;
}

Sampler::~Sampler() {
    const VkDevice device = device_->vulkan().device();
    vkDestroySampler(device, sampler_, nullptr);
    for (const auto& [bias, sampler] : biased_) vkDestroySampler(device, sampler, nullptr);
}

ShaderLayout::~ShaderLayout() {
    if (device == nullptr) return;
    const VkDevice vk = device->vulkan().device();
    vkDestroyPipelineLayout(vk, layout, nullptr);
    for (const VkDescriptorSetLayout set : sets) vkDestroyDescriptorSetLayout(vk, set, nullptr);
}

Result<std::unique_ptr<RenderPipeline>> RenderPipeline::Create(std::shared_ptr<Device> device,
                                                               const RenderPipelineDescriptor& descriptor) {
    if (descriptor.vertex == nullptr || descriptor.vertex->stage() != air::Stage::kVertex) {
        return fail("a render pipeline needs a vertex function");
    }
    if (descriptor.fragment != nullptr && descriptor.fragment->stage() != air::Stage::kFragment) {
        return fail("a render pipeline's fragment function is not one");
    }
    std::unique_ptr<RenderPipeline> out(new RenderPipeline());
    out->descriptor_ = descriptor;
    NIGHTCAP_TRY(vertex, descriptor.vertex->Compile());
    out->vertex_ = vertex->module;
    const air::EntryPoint* fragment_entry = nullptr;
    if (descriptor.fragment != nullptr) {
        NIGHTCAP_TRY(fragment, descriptor.fragment->Compile());
        out->fragment_ = fragment->module;
        fragment_entry = &fragment->entry;
        out->bloom_params_slot_ = BloomParamsSlot(*descriptor.fragment, fragment->entry);
        out->ao_steps_slot_ = AoStepsSlot(*descriptor.fragment, fragment->entry);
        out->skip_flags_ = SkipFlagsForShader(*descriptor.fragment);
    }
    NIGHTCAP_TRY_VOID(BuildLayout(out->layout_, std::move(device), {&vertex->entry, fragment_entry}));

    for (const air::Argument& argument : vertex->entry.arguments) {
        if (argument.kind == air::Argument::Kind::kBuffer && argument.index == 0) out->vertex_buffer_zero_ = &argument;
        if (argument.kind != air::Argument::Kind::kVertexInput) continue;
        const bool described =
            argument.index < kVertexAttributes &&
            Lookup(kVertexFormats, descriptor.attributes[argument.index].format).value_or(VK_FORMAT_UNDEFINED) !=
                VK_FORMAT_UNDEFINED &&
            descriptor.attributes[argument.index].buffer_index < kBufferSlots;
        if (!described) {
            return fail("the vertex function reads attribute " + std::to_string(argument.index) +
                        ", which the vertex descriptor does not give");
        }
        out->vertex_inputs_.push_back(argument.index);
        out->vertex_buffers_ |= 1U << descriptor.attributes[argument.index].buffer_index;
    }
    for (std::size_t i = 0; i < kColorTargets; ++i) {
        const ColorTarget& color = descriptor.colors[i];
        NIGHTCAP_TRY(format, AttachmentFormat(color.pixel_format, VK_IMAGE_ASPECT_COLOR_BIT));
        out->color_formats_[i] = format;
        if (!color.blending) continue;
        for (const std::uint64_t factor :
             {color.source_rgb, color.destination_rgb, color.source_alpha, color.destination_alpha}) {
            if (!Lookup(kBlendFactors, factor))
                return fail("a pipeline blends with a second colour, which is not built");
        }
        if (color.rgb_operation > VK_BLEND_OP_MAX || color.alpha_operation > VK_BLEND_OP_MAX) {
            return fail("a pipeline names a blend operation Metal does not have");
        }
    }
    NIGHTCAP_TRY(depth, AttachmentFormat(descriptor.depth_format, VK_IMAGE_ASPECT_DEPTH_BIT));
    NIGHTCAP_TRY(stencil, AttachmentFormat(descriptor.stencil_format, VK_IMAGE_ASPECT_STENCIL_BIT));
    out->depth_format_ = depth;
    out->stencil_format_ = stencil;
    const std::uint32_t samples = descriptor.sample_count;
    if (samples == 0 || samples > 64 || (samples & (samples - 1)) != 0)
        return fail("a pipeline's sample count is not one");
    return out;
}

RenderPipeline::~RenderPipeline() { DestroyAll(*layout_.device, made_); }

// Each variant is made outside the lock, so a draw needing one variant never
// waits on another's build; a second caller for the same one waits for it.
Result<VkPipeline> RenderPipeline::Get(const RenderVariant& variant) {
    const std::uint32_t key = VariantKey(*layout_.device, variant);
    const std::uint32_t bit = 1U << key;
    std::unique_lock guard(lock_);
    built_.wait(guard, [&] { return (building_ & bit) == 0; });
    if (const auto found = made_.find(key); found != made_.end()) return found->second;
    building_ |= bit;
    guard.unlock();
    Result<VkPipeline> made = Make(key);
    guard.lock();
    building_ &= ~bit;
    if (made) made_.emplace(key, *made);
    guard.unlock();
    built_.notify_all();
    return made;
}

bool RenderPipeline::Made(const RenderVariant& variant) {
    const std::uint32_t key = VariantKey(*layout_.device, variant);
    const std::lock_guard guard(lock_);
    return made_.contains(key);
}

void RenderPipeline::Warm(std::shared_ptr<RenderPipeline> pipeline) {
    if (pipeline != nullptr) Warmer::Get().Push(std::move(pipeline));
}

void RenderPipeline::AwaitWarmed() { Warmer::Get().Await(); }

Result<VkPipeline> RenderPipeline::Make(std::uint32_t key) const {
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    const auto stage = [&](VkShaderStageFlagBits bit, VkShaderModule module) {
        VkPipelineShaderStageCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage = bit;
        info.module = module;
        info.pName = "main";
        stages.push_back(info);
    };
    stage(VK_SHADER_STAGE_VERTEX_BIT, vertex_);
    if (fragment_ != VK_NULL_HANDLE) stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment_);

    std::vector<VkVertexInputBindingDescription> bindings;
    for (std::uint32_t slot = 0; slot < kBufferSlots; ++slot) {
        if ((vertex_buffers_ & (1U << slot)) == 0) continue;
        const VertexLayout& layout = descriptor_.layouts[slot];
        bindings.push_back(
            {slot, layout.stride,
             layout.step_function == 2 ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX});
    }
    std::vector<VkVertexInputAttributeDescription> attributes;
    for (const std::uint32_t index : vertex_inputs_) {
        const VertexAttribute& attribute = descriptor_.attributes[index];
        attributes.push_back({index, attribute.buffer_index, kVertexFormats[attribute.format], attribute.offset});
    }
    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount = static_cast<std::uint32_t>(bindings.size());
    vertex_input.pVertexBindingDescriptions = bindings.data();
    vertex_input.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(attributes.size());
    vertex_input.pVertexAttributeDescriptions = attributes.data();

    // The topology set while drawing must be of this one's class.
    constexpr VkPrimitiveTopology kClasses[] = {
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = kClasses[key & 3];

    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = (key & 4) != 0 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    raster.depthClampEnable = (key & 8) != 0 ? VK_TRUE : VK_FALSE;
    raster.lineWidth = 1.0F;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = static_cast<VkSampleCountFlagBits>(descriptor_.sample_count);
    multisample.alphaToCoverageEnable = descriptor_.alpha_to_coverage ? VK_TRUE : VK_FALSE;

    VkPipelineDepthStencilStateCreateInfo depth_stencil{};
    depth_stencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

    std::array<VkPipelineColorBlendAttachmentState, kColorTargets> blends{};
    std::uint32_t color_count = 0;
    for (std::size_t i = 0; i < kColorTargets; ++i) {
        const ColorTarget& color = descriptor_.colors[i];
        if (color.pixel_format == 0) continue;
        color_count = static_cast<std::uint32_t>(i) + 1;
        VkPipelineColorBlendAttachmentState& blend = blends[i];
        // Metal's mask has red highest, Vulkan's lowest.
        for (std::uint32_t bit = 0; bit < 4; ++bit) {
            if ((color.write_mask & (8U >> bit)) != 0) blend.colorWriteMask |= 1U << bit;
        }
        if (!color.blending) continue;
        blend.blendEnable = VK_TRUE;
        blend.srcColorBlendFactor = kBlendFactors[color.source_rgb];
        blend.dstColorBlendFactor = kBlendFactors[color.destination_rgb];
        blend.srcAlphaBlendFactor = kBlendFactors[color.source_alpha];
        blend.dstAlphaBlendFactor = kBlendFactors[color.destination_alpha];
        blend.colorBlendOp = static_cast<VkBlendOp>(color.rgb_operation);
        blend.alphaBlendOp = static_cast<VkBlendOp>(color.alpha_operation);
    }
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = color_count;
    blend.pAttachments = blends.data();

    constexpr VkDynamicState kDynamic[] = {
        VK_DYNAMIC_STATE_VIEWPORT,           VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_CULL_MODE,          VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,  VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,   VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP,         VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,  VK_DYNAMIC_STATE_DEPTH_BIAS,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS,
    };
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<std::uint32_t>(std::size(kDynamic));
    dynamic.pDynamicStates = kDynamic;

    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = color_count;
    rendering.pColorAttachmentFormats = color_formats_.data();
    rendering.depthAttachmentFormat = depth_format_;
    rendering.stencilAttachmentFormat = stencil_format_;

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = static_cast<std::uint32_t>(stages.size());
    info.pStages = stages.data();
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depth_stencil;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout_.layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const perf::TraceScope zone(perf::ActiveProfileTrace(), "vkCreateGraphicsPipelines", "pipeline");
    if (const VkResult result = vkCreateGraphicsPipelines(
            layout_.device->vulkan().device(), layout_.device->pipeline_cache(), 1, &info, nullptr, &pipeline);
        result != VK_SUCCESS) {
        return VulkanFail("vkCreateGraphicsPipelines", result);
    }
    return pipeline;
}

Result<std::unique_ptr<ComputePipeline>> ComputePipeline::Create(std::shared_ptr<Device> device,
                                                                 std::shared_ptr<Function> function) {
    if (function == nullptr || function->stage() != air::Stage::kKernel) {
        return fail("a compute pipeline needs a kernel function");
    }
    std::unique_ptr<ComputePipeline> out(new ComputePipeline());
    NIGHTCAP_TRY(compiled, function->Compile());
    out->module_ = compiled->module;
    if (const std::optional<AoSlots> ao = AoUpsampleSlots(*function, compiled->entry)) {
        out->ao_slots_ = std::array<std::uint32_t, 2>{ao->constants, ao->output};
    }
    out->function_ = std::move(function);
    NIGHTCAP_TRY_VOID(BuildLayout(out->layout_, std::move(device), {&compiled->entry}));
    return out;
}

ComputePipeline::~ComputePipeline() { DestroyAll(*layout_.device, made_); }

Result<VkPipeline> ComputePipeline::Get(const std::array<std::uint32_t, 3>& threads_per_group) {
    const std::lock_guard guard(lock_);
    if (const auto found = made_.find(threads_per_group); found != made_.end()) return found->second;
    std::array<VkSpecializationMapEntry, 3> entries{};
    for (std::uint32_t i = 0; i < 3; ++i) entries[i] = {air::kThreadgroupSizeSpecIds[i], 4 * i, 4};
    VkSpecializationInfo specialization{};
    specialization.mapEntryCount = 3;
    specialization.pMapEntries = entries.data();
    specialization.dataSize = sizeof(threads_per_group);
    specialization.pData = threads_per_group.data();
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module_;
    info.stage.pName = "main";
    info.stage.pSpecializationInfo = &specialization;
    info.layout = layout_.layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const perf::TraceScope zone(perf::ActiveProfileTrace(), "vkCreateComputePipelines", "pipeline");
    if (const VkResult result = vkCreateComputePipelines(
            layout_.device->vulkan().device(), layout_.device->pipeline_cache(), 1, &info, nullptr, &pipeline);
        result != VK_SUCCESS) {
        return VulkanFail("vkCreateComputePipelines", result);
    }
    made_.emplace(threads_per_group, pipeline);
    return pipeline;
}

}  // namespace nightcap::metal
