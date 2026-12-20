// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nightcap/upscale/sharpen.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#include "shaders.inc"
#include "vulkan_parts.h"

namespace nightcap::upscale {

using graphics::VulkanFail;

namespace {

constexpr parts::Binding kBindings[] = {
    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER}};

struct RegionPush {
    std::int32_t used[2];
    float vibrance;
    float contrast;
    float deband;
    float fake_bloom;
    float haze;
    float vignette;
    float warmth;
    float shadow_lift;
    float has_depth;
    float spatial_upscale;
    float fxaa;
    float contact_ao;
    float clarity;
    float aces;
};
static_assert(sizeof(RegionPush) == 64);

struct GradeParams {
    float vibrance = 0.0F;
    float contrast = 0.0F;
    float deband = 0.0F;
    float fake_bloom = 0.0F;
    float haze = 0.0F;
    float vignette = 0.0F;
    float warmth = 0.0F;
    float shadow_lift = 0.0F;
    float fxaa = 0.0F;
    float contact_ao = 0.0F;
    float clarity = 0.0F;
    float aces = 0.0F;
    const char* preset = "off";
};

bool EqualsIgnoreCase(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] + 32) : a[i];
        if (ca != b[i]) return false;
    }
    return true;
}

const GradeParams& GetGradeParams() {
    static const GradeParams params = [] {
        GradeParams out;
        if (const char* fxaa_env = std::getenv("NIGHTCAP_MOD_FXAA"); fxaa_env != nullptr && fxaa_env[0] != '\0') {
            if (EqualsIgnoreCase(fxaa_env, "1") || EqualsIgnoreCase(fxaa_env, "true") ||
                EqualsIgnoreCase(fxaa_env, "on") || EqualsIgnoreCase(fxaa_env, "yes")) {
                out.fxaa = 1.0F;
            } else if (EqualsIgnoreCase(fxaa_env, "0") || EqualsIgnoreCase(fxaa_env, "false") ||
                       EqualsIgnoreCase(fxaa_env, "off") || EqualsIgnoreCase(fxaa_env, "no")) {
                out.fxaa = 0.0F;
            } else {
                char* end = nullptr;
                const float f = std::strtof(fxaa_env, &end);
                if (end != fxaa_env) out.fxaa = std::clamp(f, 0.0F, 1.0F);
            }
        }

        const char* master = std::getenv("NIGHTCAP_MOD_RESHADE");
        const bool enabled = master != nullptr &&
                             (EqualsIgnoreCase(master, "1") || EqualsIgnoreCase(master, "true") ||
                              EqualsIgnoreCase(master, "on"));
        if (!enabled) {
            if (out.fxaa > 0.0F) {
                std::fprintf(stderr, "[nightcap-mod] Fast 1-Pass FXAA Lite: %.2f\n", out.fxaa);
            }
            return out;
        }

        const float fxaa_saved = out.fxaa;
        const char* preset_env = std::getenv("NIGHTCAP_MOD_PRESET");
        if (preset_env != nullptr && preset_env[0] != '\0') {
            if (EqualsIgnoreCase(preset_env, "hd530")) {
                out = {0.20F, 0.08F, 1.0F, 0.00F, 0.00F, 0.07F, 0.03F, 0.00F, fxaa_saved, 0.00F, 0.22F, 0.35F, "hd530"};
            } else if (EqualsIgnoreCase(preset_env, "cinema")) {
                out = {0.18F, 0.12F, 1.0F, 0.16F, 0.08F, 0.10F, 0.04F, 0.00F, fxaa_saved, 0.30F, 0.18F, 0.30F, "cinema"};
            } else if (EqualsIgnoreCase(preset_env, "anime")) {
                out = {0.30F, 0.08F, 1.0F, 0.22F, 0.07F, 0.00F, 0.03F, 0.02F, fxaa_saved, 0.30F, 0.18F, 0.30F, "anime"};
            } else if (EqualsIgnoreCase(preset_env, "crisp")) {
                out = {0.12F, 0.06F, 1.0F, 0.00F, 0.00F, 0.00F, 0.00F, 0.00F, fxaa_saved, 0.00F, 0.20F, 0.00F, "crisp"};
            } else if (EqualsIgnoreCase(preset_env, "night")) {
                out = {0.16F, 0.10F, 1.0F, 0.26F, 0.06F, 0.08F, -0.04F, 0.04F, fxaa_saved, 0.30F, 0.18F, 0.30F, "night"};
            } else {
                out.preset = "custom";
            }
        } else {
            out = {0.18F, 0.12F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, fxaa_saved, 0.0F, 0.0F, 0.0F, "custom"};
        }

        auto override_float = [](const char* name, float& target, float lo, float hi) {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return;
            char* end = nullptr;
            const float f = std::strtof(v, &end);
            if (end != v) target = std::clamp(f, lo, hi);
        };
        override_float("NIGHTCAP_MOD_VIBRANCE", out.vibrance, -0.5F, 1.0F);
        override_float("NIGHTCAP_MOD_CONTRAST", out.contrast, 0.0F, 0.5F);
        override_float("NIGHTCAP_MOD_DEBAND", out.deband, 0.0F, 1.0F);
        override_float("NIGHTCAP_MOD_FAKE_BLOOM", out.fake_bloom, 0.0F, 1.0F);
        override_float("NIGHTCAP_MOD_HAZE", out.haze, 0.0F, 0.5F);
        override_float("NIGHTCAP_MOD_VIGNETTE", out.vignette, 0.0F, 0.5F);
        override_float("NIGHTCAP_MOD_WARMTH", out.warmth, -0.25F, 0.25F);
        override_float("NIGHTCAP_MOD_SHADOW_LIFT", out.shadow_lift, 0.0F, 0.25F);
        override_float("NIGHTCAP_MOD_CONTACT_AO", out.contact_ao, 0.0F, 1.0F);
        override_float("NIGHTCAP_MOD_CLARITY", out.clarity, 0.0F, 1.0F);
        override_float("NIGHTCAP_MOD_ACES", out.aces, 0.0F, 1.0F);

        std::fprintf(stderr,
                     "[nightcap-mod] shader-pack (%s): vib=%.2f con=%.2f bloom=%.2f haze=%.2f vig=%.2f warm=%.2f "
                     "lift=%.2f fxaa=%.2f ao=%.2f cl=%.2f aces=%.2f deband=%s\n",
                     out.preset, out.vibrance, out.contrast, out.fake_bloom, out.haze, out.vignette, out.warmth,
                     out.shadow_lift, out.fxaa, out.contact_ao, out.clarity, out.aces,
                     out.deband > 0.0F ? "on" : "off");
        return out;
    }();
    return params;
}

}  // namespace

Result<std::unique_ptr<Sharpener>> Sharpener::Create(const graphics::VulkanDevice& device) {
    std::unique_ptr<Sharpener> made(new Sharpener(device));
    NIGHTCAP_TRY_VOID(made->Init());
    return made;
}

Result<void> Sharpener::Init() {
    const VkDevice device = device_.device();
    NIGHTCAP_TRY(linear, parts::Sampler(device, VK_FILTER_LINEAR));
    linear_ = linear;
    NIGHTCAP_TRY(set_layout, parts::SetLayout(device, kBindings, VK_SHADER_STAGE_FRAGMENT_BIT));
    set_layout_ = set_layout;
    NIGHTCAP_TRY(pipeline_layout,
                 parts::PipelineLayout(device, set_layout_, sizeof(RegionPush), VK_SHADER_STAGE_FRAGMENT_BIT));
    pipeline_layout_ = pipeline_layout;
    NIGHTCAP_TRY(vertex, parts::Module(device, kSaRcasVertex));
    vertex_ = vertex;
    NIGHTCAP_TRY(fragment, parts::Module(device, kSaRcasFragment));
    fragment_ = fragment;
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2};
    VkDescriptorPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.maxSets = 1;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &size;
    for (VkDescriptorPool& made : pools_) {
        if (const VkResult result = vkCreateDescriptorPool(device, &pool, nullptr, &made); result != VK_SUCCESS) {
            return VulkanFail("vkCreateDescriptorPool", result);
        }
    }
    return {};
}

Sharpener::~Sharpener() {
    const VkDevice device = device_.device();
    for (const Pipeline& made : pipelines_) vkDestroyPipeline(device, made.pipeline, nullptr);
    for (const VkDescriptorPool pool : pools_) {
        if (pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, pool, nullptr);
    }
    for (const VkShaderModule module : {vertex_, fragment_}) {
        if (module != VK_NULL_HANDLE) vkDestroyShaderModule(device, module, nullptr);
    }
    if (pipeline_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipeline_layout_, nullptr);
    if (set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
    if (linear_ != VK_NULL_HANDLE) vkDestroySampler(device, linear_, nullptr);
}

Result<VkPipeline> Sharpener::PipelineFor(const DrawTarget& target) {
    for (const Pipeline& made : pipelines_) {
        if (made.target == target) return made.pipeline;
    }
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex_;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment_;
    stages[1].pName = "main";
    const VkSpecializationMapEntry sharpness_entry{0, 0, sizeof target.sharpness};
    const VkSpecializationInfo specialization{1, &sharpness_entry, sizeof target.sharpness, &target.sharpness};
    stages[1].pSpecializationInfo = &specialization;
    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = target.samples;
    VkPipelineDepthStencilStateCreateInfo depth{};
    depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    // Only the first colour target is written, as by the client's upscale.
    std::array<VkPipelineColorBlendAttachmentState, 8> blend{};
    blend[0].colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blending{};
    blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blending.attachmentCount = target.color_count;
    blending.pAttachments = blend.data();
    const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamic_states;
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = target.color_count;
    rendering.pColorAttachmentFormats = target.colors.data();
    rendering.depthAttachmentFormat = target.depth;
    rendering.stencilAttachmentFormat = target.stencil;
    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blending;
    info.pDynamicState = &dynamic;
    info.layout = pipeline_layout_;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (const VkResult result =
            vkCreateGraphicsPipelines(device_.device(), VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
        result != VK_SUCCESS) {
        return VulkanFail("vkCreateGraphicsPipelines", result);
    }
    pipelines_.push_back({target, pipeline});
    return pipeline;
}

Result<void> Sharpener::Draw(VkCommandBuffer commands, VkImageView picture, VkImageLayout layout, VkExtent2D used,
                             const DrawTarget& target, const VkViewport& viewport, const VkRect2D& scissor,
                             VkImageView depth, VkImageLayout depth_layout, bool spatial_upscale) {
    if (target.color_count == 0) return fail("SA-RCAS draws into a colour target");
    if (used.width == 0 || used.height == 0) return fail("SA-RCAS needs a picture");
    NIGHTCAP_TRY(pipeline, PipelineFor(target));
    const VkDescriptorPool pool = pools_[draws_++ % kSlots];
    vkResetDescriptorPool(device_.device(), pool, 0);
    VkDescriptorSetAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate.descriptorPool = pool;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &set_layout_;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (const VkResult result = vkAllocateDescriptorSets(device_.device(), &allocate, &set); result != VK_SUCCESS) {
        return VulkanFail("vkAllocateDescriptorSets", result);
    }
    const bool has_depth = depth != VK_NULL_HANDLE;
    parts::Writes writes;
    writes.Sampled(set, 0, linear_, picture, layout);
    writes.Sampled(set, 1, linear_, has_depth ? depth : picture, has_depth ? depth_layout : layout);
    writes.Send(device_.device());

    const GradeParams& grade = GetGradeParams();
    const RegionPush push{
        {static_cast<std::int32_t>(used.width), static_cast<std::int32_t>(used.height)},
        grade.vibrance,
        grade.contrast,
        grade.deband,
        grade.fake_bloom,
        grade.haze,
        grade.vignette,
        grade.warmth,
        grade.shadow_lift,
        has_depth ? 1.0F : 0.0F,
        spatial_upscale ? 1.0F : 0.0F,
        grade.fxaa,
        grade.contact_ao,
        grade.clarity,
        grade.aces};
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(commands, pipeline_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push, &push);
    const VkViewport flipped{viewport.x, viewport.y + viewport.height, viewport.width, -viewport.height, 0.0F, 1.0F};
    vkCmdSetViewport(commands, 0, 1, &flipped);
    vkCmdSetScissor(commands, 0, 1, &scissor);
    vkCmdDraw(commands, 3, 1, 0, 0);
    return {};
}

}  // namespace nightcap::upscale
