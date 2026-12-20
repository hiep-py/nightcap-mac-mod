// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nightcap/metal/resources.h"

#include "buffer_recycler.h"
#include "buffer_twin.h"
#include "freer.h"
#include "hd530_mods.h"
#include "host_memory.h"
#include "render_scale.h"
#include "scene_upscale.h"
#include "nightcap/perf/trace.h"

#include <vk_mem_alloc.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace nightcap::metal {
namespace {

using graphics::VulkanFail;

bool IsCube(TextureType type) { return type == TextureType::kCube || type == TextureType::kCubeArray; }

VkImageViewType ViewType(TextureType type) {
    switch (type) {
    case TextureType::k1D: return VK_IMAGE_VIEW_TYPE_1D;
    case TextureType::k1DArray: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case TextureType::k2D:
    case TextureType::k2DMultisample: return VK_IMAGE_VIEW_TYPE_2D;
    case TextureType::k2DArray:
    case TextureType::k2DMultisampleArray: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case TextureType::kCube: return VK_IMAGE_VIEW_TYPE_CUBE;
    case TextureType::kCubeArray: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case TextureType::k3D: return VK_IMAGE_VIEW_TYPE_3D;
    }
    return VK_IMAGE_VIEW_TYPE_2D;
}

VkImageType ImageType(TextureType type) {
    if (type == TextureType::k1D || type == TextureType::k1DArray) return VK_IMAGE_TYPE_1D;
    return type == TextureType::k3D ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
}

bool ValidDescriptor(const TextureDescriptor& d) {
    if (static_cast<std::uint64_t>(d.type) > static_cast<std::uint64_t>(TextureType::k2DMultisampleArray)) return false;
    if (d.width == 0 || d.height == 0 || d.depth == 0 || d.mip_levels == 0 || d.array_length == 0) return false;
    if (!std::has_single_bit(d.sample_count) || d.sample_count > 64) return false;
    const bool multisample = d.type == TextureType::k2DMultisample || d.type == TextureType::k2DMultisampleArray;
    if (multisample != (d.sample_count > 1)) return false;
    if (d.type != TextureType::k3D && d.depth != 1) return false;
    return !IsCube(d.type) || d.width == d.height;
}

std::atomic<std::int64_t> g_live_buffers{0};
std::atomic<std::int64_t> g_live_textures{0};

std::mutex g_created_hook_lock;
DeviceCreatedHook& CreatedHook() {
    static auto* hook = new DeviceCreatedHook;
    return *hook;
}

// Joins are rare: once per large buffer the GPU uses.
std::mutex g_join_lock;

std::mutex g_recyclers_lock;
std::vector<BufferRecycler*>& LiveRecyclers() {
    static auto* live = new std::vector<BufferRecycler*>;
    return *live;
}

}  // namespace

void SetDeviceCreatedHook(DeviceCreatedHook hook) {
    const std::lock_guard guard(g_created_hook_lock);
    CreatedHook() = std::move(hook);
}

std::int64_t LiveBuffers() { return g_live_buffers.load(std::memory_order_relaxed); }
std::int64_t LiveTextures() { return g_live_textures.load(std::memory_order_relaxed); }

Result<std::shared_ptr<Device>> Device::Create() {
    NIGHTCAP_TRY(vulkan, graphics::VulkanDevice::Create());
    std::shared_ptr<Device> out(new Device());
    out->capabilities_ = QueryCapabilities(vulkan->physical_device());
    out->recycler_ = std::make_unique<BufferRecycler>(vulkan->allocator());
    out->twins_ = std::make_unique<TwinBook>(TwinBudget(out->capabilities_));
    out->freer_ = std::make_unique<Freer>();
    out->host_backed_ = CanImportHostPages(*vulkan);
    if (GetHd530Mods().pipeline_cache) {
        std::vector<std::byte> initial;
        std::filesystem::path cache_path;
        if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] == '/') {
            cache_path = std::filesystem::path(xdg) / "nightcap" / "vk-pipeline-cache.bin";
        } else if (const char* home = std::getenv("HOME"); home != nullptr && home[0] == '/') {
            cache_path = std::filesystem::path(home) / ".cache" / "nightcap" / "vk-pipeline-cache.bin";
        }
        if (!cache_path.empty()) {
            std::ifstream in(cache_path, std::ios::binary | std::ios::ate);
            if (in) {
                const auto len = in.tellg();
                if (len > 0 && len <= 128 * 1024 * 1024) {
                    initial.resize(static_cast<std::size_t>(len));
                    in.seekg(0);
                    if (!in.read(reinterpret_cast<char*>(initial.data()), len)) initial.clear();
                }
            }
        }
        VkPipelineCacheCreateInfo cache_info{};
        cache_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        cache_info.initialDataSize = initial.size();
        cache_info.pInitialData = initial.empty() ? nullptr : initial.data();
        if (vkCreatePipelineCache(vulkan->device(), &cache_info, nullptr, &out->pipeline_cache_) == VK_SUCCESS) {
            std::fprintf(stderr, "[nightcap-mod] VkPipelineCache loaded (%zu KiB)\n", initial.size() / 1024);
        }
    }
    out->vulkan_ = std::move(vulkan);
    out->upscaler_ = std::make_unique<SceneUpscaler>(*out);
    static std::once_flag registered;
    std::call_once(registered, [] {
        std::atexit([] {
            const std::lock_guard guard(g_recyclers_lock);
            for (BufferRecycler* recycler : LiveRecyclers()) recycler->Stop();
        });
    });
    {
        const std::lock_guard guard(g_recyclers_lock);
        LiveRecyclers().push_back(out->recycler_.get());
    }
    DeviceCreatedHook hook;
    {
        const std::lock_guard guard(g_created_hook_lock);
        hook = CreatedHook();
    }
    if (hook) hook(*out);
    return out;
}

Device::~Device() {
    // Queued frees use the recycler and the allocator.
    if (freer_ != nullptr) freer_->Stop();
    upscaler_.reset();
    if (pipeline_cache_ != VK_NULL_HANDLE && vulkan_ != nullptr) {
        std::size_t size = 0;
        if (vkGetPipelineCacheData(vulkan_->device(), pipeline_cache_, &size, nullptr) == VK_SUCCESS && size > 0 &&
            size <= 128 * 1024 * 1024) {
            std::vector<std::byte> data(size);
            if (vkGetPipelineCacheData(vulkan_->device(), pipeline_cache_, &size, data.data()) == VK_SUCCESS) {
                std::filesystem::path cache_path;
                if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] == '/') {
                    cache_path = std::filesystem::path(xdg) / "nightcap" / "vk-pipeline-cache.bin";
                } else if (const char* home = std::getenv("HOME"); home != nullptr && home[0] == '/') {
                    cache_path = std::filesystem::path(home) / ".cache" / "nightcap" / "vk-pipeline-cache.bin";
                }
                if (!cache_path.empty()) {
                    std::error_code ec;
                    std::filesystem::create_directories(cache_path.parent_path(), ec);
                    const std::filesystem::path tmp = cache_path.string() + ".tmp";
                    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
                    if (out) {
                        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(size));
                        out.close();
                        std::filesystem::rename(tmp, cache_path, ec);
                        std::fprintf(stderr, "[nightcap-mod] VkPipelineCache saved (%zu KiB)\n", size / 1024);
                    }
                }
            }
        }
        vkDestroyPipelineCache(vulkan_->device(), pipeline_cache_, nullptr);
        pipeline_cache_ = VK_NULL_HANDLE;
    }
    {
        const std::lock_guard guard(g_recyclers_lock);
        std::erase(LiveRecyclers(), recycler_.get());
    }
    recycler_.reset();
}

Result<std::shared_ptr<Buffer>> Buffer::Create(std::shared_ptr<Device> device, std::uint64_t length,
                                               StorageMode storage) {
    perf::TraceScope zone(perf::ActiveProfileTrace(), "create buffer", "memory");
    zone.Arg("kib", static_cast<std::int64_t>(length >> 10));
    zone.Arg("storage", static_cast<std::int64_t>(storage));
    if (length == 0) return fail("a buffer needs a length");
    if (length > device->capabilities().max_buffer_length) {
        return fail("buffer of " + std::to_string(length) + " bytes is over the device's limit");
    }
    if (storage != StorageMode::kPrivate && device->host_backed() && length >= Device::kHostBackedSmallest) {
        // mmap's pages are zero, as Metal's new buffers are.
        NIGHTCAP_TRY(pages, MapHostPages(device->vulkan(), length));
        std::shared_ptr<Buffer> out = std::make_shared<Buffer>(Key{});
        out->length_ = length;
        out->allocated_ = pages.size;
        out->host_size_ = pages.size;
        out->contents_ = pages.pointer;
        out->storage_ = storage;
        out->wants_twin_ = storage == StorageMode::kManaged && device->twins().enabled();
        device->NoteAllocated(out->allocated_);
        g_live_buffers.fetch_add(1, std::memory_order_relaxed);
        zone.Arg("host", 1);
        out->device_ = std::move(device);
        return out;
    }
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = length;
    info.usage = kBufferUsage;
    if (storage != StorageMode::kPrivate) {
        if (const auto reused = device->recycler().Take(length, storage)) {
            std::shared_ptr<Buffer> out = std::make_shared<Buffer>(Key{});
            out->buffer_ = reused->buffer;
            out->allocation_ = reused->allocation;
            out->length_ = reused->length;
            out->allocated_ = reused->allocated;
            out->contents_ = reused->contents;
            out->storage_ = storage;
            out->wants_twin_ = storage == StorageMode::kManaged && device->twins().enabled();
            device->NoteAllocated(out->allocated_);
            g_live_buffers.fetch_add(1, std::memory_order_relaxed);
            zone.Arg("recycled", 1);
            out->device_ = std::move(device);
            return out;
        }
    }
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO;
    if (storage != StorageMode::kPrivate) {
        // The client reads these back as well as writing them.
        allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        // Metal's shared memory needs no flush either way; Intel GPUs without a
        // shared LLC offer cached memory only as non-coherent.
        allocation.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (length >= BufferRecycler::kSmallest) {
            allocation.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        }
    }
    std::shared_ptr<Buffer> out = std::make_shared<Buffer>(Key{});
    VmaAllocationInfo allocated{};
    VkBuffer made = VK_NULL_HANDLE;
    if (const VkResult result =
            vmaCreateBuffer(device->vulkan().allocator(), &info, &allocation, &made, &out->allocation_, &allocated);
        result != VK_SUCCESS) {
        return VulkanFail("vmaCreateBuffer", result);
    }
    out->buffer_.store(made, std::memory_order_relaxed);
    out->length_ = length;
    out->allocated_ = allocated.size;
    out->contents_ = allocated.pMappedData;
    // Metal's new buffers are zero-filled; reused memory is not.
    if (out->contents_ != nullptr) std::fill_n(static_cast<std::byte*>(out->contents_), length, std::byte{0});
    out->storage_ = storage;
    out->wants_twin_ = storage == StorageMode::kManaged && device->twins().enabled();
    device->NoteAllocated(out->allocated_);
    g_live_buffers.fetch_add(1, std::memory_order_relaxed);
    if (out->allocated_ >= (std::size_t{256} << 20)) {
        std::fprintf(stderr, "[metal] large buffer: %zu MiB, storage %d\n",
                     static_cast<std::size_t>(out->allocated_ >> 20), static_cast<int>(storage));
    }
    out->device_ = std::move(device);
    return out;
}

Result<std::shared_ptr<Buffer>> Buffer::CreateStaging(std::shared_ptr<Device> device, std::uint64_t length) {
    if (length == 0) return fail("a buffer needs a length");
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = length;
    info.usage = kBufferUsage;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO;
    allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    std::shared_ptr<Buffer> out = std::make_shared<Buffer>(Key{});
    VmaAllocationInfo allocated{};
    VkBuffer made = VK_NULL_HANDLE;
    if (const VkResult result =
            vmaCreateBuffer(device->vulkan().allocator(), &info, &allocation, &made, &out->allocation_, &allocated);
        result != VK_SUCCESS) {
        return VulkanFail("vmaCreateBuffer", result);
    }
    out->buffer_.store(made, std::memory_order_relaxed);
    out->length_ = length;
    out->allocated_ = allocated.size;
    out->contents_ = allocated.pMappedData;
    out->staging_ = true;
    device->NoteAllocated(out->allocated_);
    g_live_buffers.fetch_add(1, std::memory_order_relaxed);
    out->device_ = std::move(device);
    return out;
}

void Buffer::Flush(std::uint64_t offset, std::uint64_t bytes) const {
    if (allocation_ != nullptr) vmaFlushAllocation(device_->vulkan().allocator(), allocation_, offset, bytes);
}

VkBuffer Buffer::JoinGpu() const {
    if (host_size_ == 0) return VK_NULL_HANDLE;
    const std::lock_guard guard(g_join_lock);
    if (const VkBuffer joined = buffer_.load(std::memory_order_relaxed); joined != VK_NULL_HANDLE) return joined;
    perf::TraceScope zone(perf::ActiveProfileTrace(), "join buffer to gpu", "memory");
    zone.Arg("kib", static_cast<std::int64_t>(length_ >> 10));
    auto import = ImportHostPages(device_->vulkan(), {contents_, host_size_});
    if (!import) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true))
            std::fprintf(stderr, "[metal] buffer cannot join the GPU: %s\n", import.error().message.c_str());
        return VK_NULL_HANDLE;
    }
    host_memory_ = import->memory;
    buffer_.store(import->buffer, std::memory_order_release);
    return import->buffer;
}

Buffer::Buffer(Key) {}

Buffer::~Buffer() {
    if (device_ == nullptr) return;
    device_->NoteFreed(allocated_);
    g_live_buffers.fetch_sub(1, std::memory_order_relaxed);
    VkBuffer twin = VK_NULL_HANDLE;
    VmaAllocation twin_allocation = nullptr;
    if (twin_state_ != nullptr) {
        twin = twin_.load(std::memory_order_relaxed);
        twin_allocation = twin_state_->allocation;
        device_->twins().Release(twin_state_->bytes);
    }
    const BufferRecycler::Held held{
        buffer_.load(std::memory_order_acquire), allocation_, contents_, length_, allocated_, storage_, {}};
    // The device runs what is queued before its own parts go.
    Device& device = *device_;
    device.freer().Push(
        [&device, twin, twin_allocation, held, host_memory = host_memory_, host_size = host_size_, staging = staging_] {
            const VmaAllocator allocator = device.vulkan().allocator();
            if (twin != VK_NULL_HANDLE) vmaDestroyBuffer(allocator, twin, twin_allocation);
            if (host_size != 0) {
                // Vulkan needs imported pages mapped until their memory is freed.
                ReleaseHostImport(device.vulkan(), {held.buffer, host_memory});
                UnmapHostPages({held.contents, host_size});
            } else if (staging || !device.recycler().Give(held)) {
                vmaDestroyBuffer(allocator, held.buffer, held.allocation);
            }
        });
}

Result<std::unique_ptr<Texture>> Texture::Create(std::shared_ptr<Device> device, const TextureDescriptor& descriptor,
                                                 bool as_asked) {
    perf::TraceScope zone(perf::ActiveProfileTrace(), "create texture", "memory");
    zone.Arg("width", static_cast<std::int64_t>(descriptor.width));
    zone.Arg("height", static_cast<std::int64_t>(descriptor.height));
    if (!ValidDescriptor(descriptor)) return fail("the texture descriptor is not valid");
    const std::optional<PixelFormat> format = FindPixelFormat(descriptor.pixel_format);
    if (!format) return fail("pixel format " + std::to_string(descriptor.pixel_format) + " has no Vulkan format");
    const bool color = (format->aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
    std::unique_ptr<Texture> out(new Texture());
    out->descriptor_ = descriptor;
    out->asked_ = {descriptor.width, descriptor.height};
    if (const std::optional<VkExtent2D> scaled = as_asked ? std::nullopt : ScaledTargetSize(descriptor)) {
        out->descriptor_.width = scaled->width;
        out->descriptor_.height = scaled->height;
    }
    out->format_ = *format;

    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.flags = IsCube(descriptor.type) ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    info.imageType = ImageType(descriptor.type);
    info.format = format->format;
    info.extent = {out->descriptor_.width, out->descriptor_.height, descriptor.depth};
    info.mipLevels = descriptor.mip_levels;
    info.arrayLayers = out->layers();
    info.samples = static_cast<VkSampleCountFlagBits>(descriptor.sample_count);
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if ((descriptor.usage & kTextureUsageRenderTarget) != 0) {
        info.usage |= color ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }
    if ((descriptor.usage & kTextureUsageShaderWrite) != 0) info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    // Asked first: creating an image the device cannot make is undefined.
    VkImageFormatProperties limits{};
    if (const VkResult result =
            vkGetPhysicalDeviceImageFormatProperties(device->vulkan().physical_device(), info.format, info.imageType,
                                                     info.tiling, info.usage, info.flags, &limits);
        result != VK_SUCCESS) {
        return VulkanFail("vkGetPhysicalDeviceImageFormatProperties", result);
    }
    if (info.extent.width > limits.maxExtent.width || info.extent.height > limits.maxExtent.height ||
        info.extent.depth > limits.maxExtent.depth || info.mipLevels > limits.maxMipLevels ||
        info.arrayLayers > limits.maxArrayLayers ||
        (limits.sampleCounts & static_cast<VkSampleCountFlags>(info.samples)) == 0) {
        return fail("the device cannot make a texture of this size or sample count");
    }

    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO;
    VmaAllocationInfo allocated{};
    if (const VkResult result = vmaCreateImage(device->vulkan().allocator(), &info, &allocation, &out->image_,
                                               &out->allocation_, &allocated);
        result != VK_SUCCESS) {
        return VulkanFail("vmaCreateImage", result);
    }
    out->allocated_ = allocated.size;
    device->NoteAllocated(out->allocated_);
    g_live_textures.fetch_add(1, std::memory_order_relaxed);
    if (out->allocated_ >= (std::size_t{256} << 20)) {
        std::fprintf(stderr, "[metal] large texture: %zu MiB\n", static_cast<std::size_t>(out->allocated_ >> 20));
    }
    out->device_ = std::move(device);

    VkImageViewCreateInfo view{};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = out->image_;
    view.viewType = ViewType(descriptor.type);
    view.format = format->format;
    if (format->alpha_in_red) {
        view.components = {
            VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_R};
    }
    // A shader samples one aspect: of depth and stencil, the depth.
    const bool depth = (format->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    const VkImageAspectFlags sampled = depth ? VkImageAspectFlags{VK_IMAGE_ASPECT_DEPTH_BIT} : format->aspects;
    view.subresourceRange = {sampled, 0, info.mipLevels, 0, info.arrayLayers};
    if (const VkResult result = vkCreateImageView(out->device_->vulkan().device(), &view, nullptr, &out->view_);
        result != VK_SUCCESS) {
        return VulkanFail("vkCreateImageView", result);
    }
    return out;
}

std::unique_ptr<Texture> Texture::WrapSwapchainImage(VkImage image, VkImageView view, VkSemaphore acquired,
                                                     std::uint64_t pixel_format, VkExtent2D extent,
                                                     std::shared_ptr<ImageOwner> owner, std::uint64_t generation) {
    std::unique_ptr<Texture> out(new Texture());
    out->owner_ = std::move(owner);
    out->generation_ = generation;
    out->acquire_wait_ = acquired;
    out->image_ = image;
    out->view_ = view;
    out->descriptor_.pixel_format = pixel_format;
    out->descriptor_.width = extent.width;
    out->descriptor_.height = extent.height;
    out->asked_ = extent;
    out->descriptor_.usage = kTextureUsageRenderTarget;
    out->descriptor_.storage = StorageMode::kPrivate;
    if (const std::optional<PixelFormat> format = FindPixelFormat(pixel_format)) out->format_ = *format;
    return out;
}

std::uint32_t Texture::layers() const { return descriptor_.array_length * (IsCube(descriptor_.type) ? 6U : 1U); }

VkExtent3D Texture::LevelExtent(std::uint32_t level) const {
    return {
        std::max(descriptor_.width >> level, 1U), std::max(descriptor_.height >> level, 1U),
        std::max(descriptor_.depth >> level, 1U)};
}

VkImageView Texture::AttachmentView(std::uint32_t level, std::uint32_t slice) {
    if (is_drawable()) return level == 0 && slice == 0 ? view_ : VK_NULL_HANDLE;
    // A 3D texture's slices are depth planes, which Vulkan cannot view singly.
    if (level >= descriptor_.mip_levels || slice >= layers()) return VK_NULL_HANDLE;
    const std::lock_guard guard(views_lock_);
    VkImageView& cached = attachment_views_[{level, slice}];
    if (cached != VK_NULL_HANDLE) return cached;
    VkImageViewCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info.image = image_;
    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    info.format = format_.format;
    info.subresourceRange = {format_.aspects, level, 1, slice, 1};
    if (vkCreateImageView(device_->vulkan().device(), &info, nullptr, &cached) != VK_SUCCESS) cached = VK_NULL_HANDLE;
    return cached;
}

Texture::~Texture() {
    if (device_ == nullptr) return;
    device_->NoteFreed(allocated_);
    g_live_textures.fetch_sub(1, std::memory_order_relaxed);
    std::vector<VkImageView> views;
    for (const auto& [key, view] : attachment_views_) {
        if (view != VK_NULL_HANDLE) views.push_back(view);
    }
    if (view_ != VK_NULL_HANDLE) views.push_back(view_);
    Device& device = *device_;
    device.freer().Push([&device, views = std::move(views), image = image_, allocation = allocation_] {
        for (const VkImageView view : views) vkDestroyImageView(device.vulkan().device(), view, nullptr);
        vmaDestroyImage(device.vulkan().allocator(), image, allocation);
    });
}

}  // namespace nightcap::metal
