// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nightcap/graphics/vulkan_swapchain.h"

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_video.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "nightcap/graphics/surface_commits.h"
#include "nightcap/graphics/vulkan_present_mode.h"
#include "nightcap/perf/trace.h"

namespace nightcap::graphics {
namespace {

using perf::ActiveProfileTrace;
using perf::TraceScope;

constexpr std::uint32_t kNoExtent = std::numeric_limits<std::uint32_t>::max();
// Long enough for a compositor to release an image, short enough that a
// hidden window does not hang the render thread.

std::uint64_t NowNs() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

}

DriverWaits& DriverWaitTotals() {
    static DriverWaits totals;
    return totals;
}

std::uint64_t SteadyNowNs() { return NowNs(); }

namespace {

Result<VkSemaphore> NewSemaphore(VkDevice device) {
    VkSemaphoreCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    if (const VkResult result = vkCreateSemaphore(device, &info, nullptr, &semaphore); result != VK_SUCCESS) {
        return VulkanFail("vkCreateSemaphore", result);
    }
    return semaphore;
}

bool FrameGenEnvEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NIGHTCAP_MOD_FRAMEGEN");
        if (v == nullptr || v[0] == '\0') return false;
        const std::string_view sv(v);
        return sv == "1" || sv == "true" || sv == "on" || sv == "yes";
    }();
    return enabled;
}

}  // namespace

VkSurfaceFormatKHR PickSurfaceFormat(std::span<const VkSurfaceFormatKHR> formats) {
    for (const VkFormat wanted : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM}) {
        for (const VkSurfaceFormatKHR& format : formats) {
            if (format.format == wanted && format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return format;
        }
    }
    return formats.front();
}

VkExtent2D PickExtent(const VkSurfaceCapabilitiesKHR& capabilities, VkExtent2D window_pixels) {
    // Wayland reports no extent of its own: the swapchain sets the size.
    if (capabilities.currentExtent.width != kNoExtent) return capabilities.currentExtent;
    return {
        std::clamp(window_pixels.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
        std::clamp(window_pixels.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height)};
}

VkCompositeAlphaFlagBitsKHR PickCompositeAlpha(VkCompositeAlphaFlagsKHR supported) {
    for (const VkCompositeAlphaFlagBitsKHR wanted :
         {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
          VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR}) {
        if ((supported & static_cast<VkCompositeAlphaFlagsKHR>(wanted)) != 0) return wanted;
    }
    return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
}

std::optional<std::uint64_t> PresentWatch::TakeStall(std::uint64_t now_ns) {
    const std::uint64_t started = started_ns_.load(std::memory_order_acquire);
    if (started == 0 || now_ns < started || now_ns - started < kStallNs) return std::nullopt;
    if (reported_ns_.exchange(started, std::memory_order_acq_rel) == started) return std::nullopt;
    return now_ns - started;
}

Result<std::unique_ptr<VulkanSwapchain>> VulkanSwapchain::Create(const VulkanDevice& device, SDL_Window* window) {
    std::unique_ptr<VulkanSwapchain> out(new VulkanSwapchain(device, window));
    NIGHTCAP_TRY_VOID(out->OpenSurface());

    int width = 0;
    int height = 0;
    if (!SDL_GetWindowSizeInPixels(window, &width, &height)) {
        return fail(std::string("SDL_GetWindowSizeInPixels failed: ") + SDL_GetError());
    }
    out->SetPixelSize(static_cast<std::uint32_t>(std::max(width, 0)), static_cast<std::uint32_t>(std::max(height, 0)));
    NIGHTCAP_TRY(built, out->Rebuild());
    (void)built;
    return out;
}

Result<void> VulkanSwapchain::OpenSurface() {
    if (!SDL_Vulkan_CreateSurface(window_, device_.instance(), nullptr, &surface_)) {
        return fail(std::string("SDL_Vulkan_CreateSurface failed: ") + SDL_GetError());
    }
    VkBool32 can_present = VK_FALSE;
    if (const VkResult result = vkGetPhysicalDeviceSurfaceSupportKHR(device_.physical_device(), device_.queue_family(),
                                                                     surface_, &can_present);
        result != VK_SUCCESS) {
        return VulkanFail("vkGetPhysicalDeviceSurfaceSupportKHR", result);
    }
    if (can_present != VK_TRUE) return fail(device_.name() + " cannot present to this window");
    return {};
}

Result<void> VulkanSwapchain::ReplaceSurface() {
    {
        std::unique_lock<std::mutex> submits;
        if (submit_lock_ != nullptr) submits = std::unique_lock(*submit_lock_);
        vkDeviceWaitIdle(device_.device());
    }
    // A new swapchain can't retire one made on another surface.
    DestroyImages();
    if (swapchain_ != VK_NULL_HANDLE) vkDestroySwapchainKHR(device_.device(), swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
    // Queued drawables check it before presenting the destroyed images.
    ++generation_;
    SDL_Vulkan_DestroySurface(device_.instance(), surface_, nullptr);
    surface_ = VK_NULL_HANDLE;
    std::fputs("  [vulkan] window surface lost; opening a new one\n", stderr);
    if (Result<void> opened = OpenSurface(); !opened) {
        // Stays lost, so the next acquire tries again instead of using no surface.
        if (surface_ != VK_NULL_HANDLE) SDL_Vulkan_DestroySurface(device_.instance(), surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
        return opened;
    }
    surface_lost_.store(false, std::memory_order_release);
    return {};
}

VulkanSwapchain::~VulkanSwapchain() {
    WindowSurfaceCommits().ClearSettler(this);
    std::unique_lock<std::mutex> submits;
    if (submit_lock_ != nullptr) submits = std::unique_lock(*submit_lock_);
    vkDeviceWaitIdle(device_.device());
    DestroyImages();
    if (swapchain_ != VK_NULL_HANDLE) vkDestroySwapchainKHR(device_.device(), swapchain_, nullptr);
    if (surface_ != VK_NULL_HANDLE) SDL_Vulkan_DestroySurface(device_.instance(), surface_, nullptr);
}

void VulkanSwapchain::DestroyImages() {
    for (const VkImageView view : views_) vkDestroyImageView(device_.device(), view, nullptr);
    for (const VkSemaphore semaphore : acquire_semaphores_) vkDestroySemaphore(device_.device(), semaphore, nullptr);
    for (const VkSemaphore semaphore : rendered_semaphores_) vkDestroySemaphore(device_.device(), semaphore, nullptr);
    for (const VkSemaphore semaphore : extra_spares_) vkDestroySemaphore(device_.device(), semaphore, nullptr);
    vkDestroySemaphore(device_.device(), spare_acquire_, nullptr);
    {
        const std::lock_guard guard(waited_lock_);
        waited_.clear();
    }
    views_.clear();
    images_.clear();
    acquire_semaphores_.clear();
    rendered_semaphores_.clear();
    extra_spares_.clear();
    extra_spare_next_ = 0;
    spare_acquire_ = VK_NULL_HANDLE;
}

void VulkanSwapchain::SetPixelSize(std::uint32_t width, std::uint32_t height) {
    const std::uint32_t old_width = pixel_width_.exchange(width, std::memory_order_acq_rel);
    const std::uint32_t old_height = pixel_height_.exchange(height, std::memory_order_acq_rel);
    // A Wayland swapchain never goes out of date by itself.
    if (old_width != width || old_height != height) stale_.store(true, std::memory_order_release);
}

Result<bool> VulkanSwapchain::Rebuild() {
    const VkPhysicalDevice physical = device_.physical_device();
    const VkDevice device = device_.device();
    // Cleared first, so a resize during the rebuild marks it stale again.
    stale_.store(false, std::memory_order_release);

    VkSurfaceCapabilitiesKHR capabilities{};
    if (const VkResult result = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface_, &capabilities);
        result != VK_SUCCESS) {
        return VulkanFail("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", result);
    }
    const VkExtent2D extent = PickExtent(
        capabilities, {pixel_width_.load(std::memory_order_acquire), pixel_height_.load(std::memory_order_acquire)});
    if (extent.width == 0 || extent.height == 0) {
        stale_.store(true, std::memory_order_release);
        return false;
    }

    std::uint32_t count = 0;
    if (const VkResult result = vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface_, &count, nullptr);
        result != VK_SUCCESS) {
        return VulkanFail("vkGetPhysicalDeviceSurfaceFormatsKHR", result);
    }
    std::vector<VkSurfaceFormatKHR> formats(count);
    if (const VkResult result = vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface_, &count, formats.data());
        result != VK_SUCCESS && result != VK_INCOMPLETE) {
        return VulkanFail("vkGetPhysicalDeviceSurfaceFormatsKHR", result);
    }
    formats.resize(count);
    if (formats.empty()) return fail("the window surface has no formats");

    if (const VkResult result = vkGetPhysicalDeviceSurfacePresentModesKHR(physical, surface_, &count, nullptr);
        result != VK_SUCCESS) {
        return VulkanFail("vkGetPhysicalDeviceSurfacePresentModesKHR", result);
    }
    std::vector<VkPresentModeKHR> modes(count);
    if (const VkResult result = vkGetPhysicalDeviceSurfacePresentModesKHR(physical, surface_, &count, modes.data());
        result != VK_SUCCESS && result != VK_INCOMPLETE) {
        return VulkanFail("vkGetPhysicalDeviceSurfacePresentModesKHR", result);
    }
    modes.resize(count);
    if (!device_.fifo_latest_ready()) std::erase(modes, VK_PRESENT_MODE_FIFO_LATEST_READY_KHR);
    const VkPresentModeKHR mode = ChoosePresentMode(CurrentPresentModePolicy(), modes).mode;

    const VkSurfaceFormatKHR format = PickSurfaceFormat(formats);
    constexpr VkImageUsageFlags kOptionalUsage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkSwapchainCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    info.surface = surface_;
    if (FrameGenEnvEnabled()) {
        const std::uint32_t most =
            capabilities.maxImageCount == 0 ? std::numeric_limits<std::uint32_t>::max() : capabilities.maxImageCount;
        info.minImageCount =
            std::clamp(std::max<std::uint32_t>(6, kPreferredSwapchainImages), std::min(capabilities.minImageCount, most),
                       most);
    } else {
        info.minImageCount = SwapchainImageCount(capabilities.minImageCount, capabilities.maxImageCount);
    }
    info.imageFormat = format.format;
    info.imageColorSpace = format.colorSpace;
    info.imageExtent = extent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (capabilities.supportedUsageFlags & kOptionalUsage);
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = capabilities.currentTransform;
    info.compositeAlpha = PickCompositeAlpha(capabilities.supportedCompositeAlpha);
    info.presentMode = mode;
    info.clipped = VK_TRUE;
    info.oldSwapchain = swapchain_;

    // The old swapchain's images may still be in flight.
    {
        std::unique_lock<std::mutex> submits;
        if (submit_lock_ != nullptr) submits = std::unique_lock(*submit_lock_);
        vkDeviceWaitIdle(device);
    }
    VkSwapchainKHR created = VK_NULL_HANDLE;
    const VkResult create_result = CreateSwapchainWithFallback(
        info, VK_PRESENT_MODE_FIFO_KHR,
        [&](const VkSwapchainCreateInfoKHR& i) { return vkCreateSwapchainKHR(device, &i, nullptr, &created); });
    if (create_result != VK_SUCCESS) return VulkanFail("vkCreateSwapchainKHR", create_result);
    DestroyImages();
    if (swapchain_ != VK_NULL_HANDLE) vkDestroySwapchainKHR(device, swapchain_, nullptr);
    swapchain_ = created;
    format_ = format;
    extent_ = extent;
    usage_ = info.imageUsage;
    present_mode_ = info.presentMode;

    if (const VkResult result = vkGetSwapchainImagesKHR(device, swapchain_, &count, nullptr); result != VK_SUCCESS) {
        return VulkanFail("vkGetSwapchainImagesKHR", result);
    }
    ++generation_;
    surface_min_images_ = capabilities.minImageCount;
    images_.resize(count);
    if (const VkResult result = vkGetSwapchainImagesKHR(device, swapchain_, &count, images_.data());
        result != VK_SUCCESS) {
        return VulkanFail("vkGetSwapchainImagesKHR", result);
    }
    for (const VkImage image : images_) {
        VkImageViewCreateInfo view_info{};
        view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view_info.image = image;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = format.format;
        view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        if (const VkResult result = vkCreateImageView(device, &view_info, nullptr, &view); result != VK_SUCCESS) {
            return VulkanFail("vkCreateImageView", result);
        }
        views_.push_back(view);

        for (std::vector<VkSemaphore>* semaphores : {&acquire_semaphores_, &rendered_semaphores_}) {
            NIGHTCAP_TRY(semaphore, NewSemaphore(device));
            semaphores->push_back(semaphore);
        }
    }
    NIGHTCAP_TRY(spare, NewSemaphore(device));
    spare_acquire_ = spare;
    if (FrameGenEnvEnabled()) {
        for (int i = 0; i < 4; ++i) {
            NIGHTCAP_TRY(extra, NewSemaphore(device));
            extra_spares_.push_back(extra);
        }
        extra_spare_next_ = 0;
    }
    std::fprintf(stderr, "  [vulkan] swapchain %ux%u, %zu images (asked %u), %s\n", extent.width, extent.height,
                 images_.size(), info.minImageCount, PresentModeKhrName(present_mode_));
    return true;
}

std::uint32_t VulkanSwapchain::hold_limit() const {
    const auto images = static_cast<std::uint32_t>(images_.size());
    if (images == 0) return std::numeric_limits<std::uint32_t>::max();
    const std::uint32_t base = images > surface_min_images_ ? images - surface_min_images_ + 1 : 1;
    if (FrameGenEnvEnabled() && images >= 4 && base >= 3) return 2U;
    return base;
}

Result<std::optional<VulkanSwapchain::Frame>> VulkanSwapchain::TryAcquireSameGeneration() {
    if (surface_lost_.load(std::memory_order_acquire) || stale_.load(std::memory_order_acquire) ||
        swapchain_ == VK_NULL_HANDLE || extra_spares_.empty()) {
        return std::nullopt;
    }
    VkSemaphore chosen = VK_NULL_HANDLE;
    const std::size_t n = extra_spares_.size();
    for (std::size_t step = 0; step < n; ++step) {
        const std::size_t idx = (extra_spare_next_ + step) % n;
        const VkSemaphore cand = extra_spares_[idx];
        std::optional<Waited> waited = TakeWaited(cand);
        if (const std::shared_ptr<const void> owner = waited ? waited->owner.lock() : nullptr) {
            VkSemaphoreWaitInfo wait{};
            wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wait.semaphoreCount = 1;
            wait.pSemaphores = &waited->timeline;
            wait.pValues = &waited->value;
            const VkResult done = vkWaitSemaphores(device_.device(), &wait, 0);
            if (done == VK_TIMEOUT) {
                NoteWaited(waited->acquired, waited->timeline, waited->value, waited->owner);
                continue;
            }
            if (done != VK_SUCCESS) return VulkanFail("vkWaitSemaphores", done);
        }
        chosen = cand;
        extra_spare_next_ = (idx + 1) % n;
        break;
    }
    if (chosen == VK_NULL_HANDLE) return std::nullopt;

    std::uint32_t index = 0;
    const VkResult result =
        vkAcquireNextImageKHR(device_.device(), swapchain_, 0, chosen, VK_NULL_HANDLE, &index);
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_ERROR_SURFACE_LOST_KHR) {
        if (result == VK_ERROR_SURFACE_LOST_KHR) surface_lost_.store(true, std::memory_order_release);
        stale_.store(true, std::memory_order_release);
        return std::nullopt;
    }
    if (result == VK_TIMEOUT || result == VK_NOT_READY) return std::nullopt;
    if (result == VK_SUBOPTIMAL_KHR) {
        stale_.store(true, std::memory_order_release);
    } else if (result != VK_SUCCESS) {
        return VulkanFail("vkAcquireNextImageKHR", result);
    }
    return Frame{
        index, images_[index], views_[index], format_.format, extent_, chosen, rendered_semaphores_[index],
        generation_};
}

Result<std::optional<VulkanSwapchain::Frame>> VulkanSwapchain::Acquire(std::uint64_t timeout_ns) {
    // Twice: an out-of-date swapchain is rebuilt once and tried again.
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (surface_lost_.load(std::memory_order_acquire)) NIGHTCAP_TRY_VOID(ReplaceSurface());
        if (stale_.load(std::memory_order_acquire) || swapchain_ == VK_NULL_HANDLE) {
            NIGHTCAP_TRY(built, Rebuild());
            if (!built) return std::nullopt;
        }
        const VkSemaphore semaphore = spare_acquire_;
        std::optional<Waited> waited = TakeWaited(semaphore);
        // A gone owner already reached the value and destroyed the timeline; a held one keeps it.
        if (const std::shared_ptr<const void> owner = waited ? waited->owner.lock() : nullptr) {
            VkSemaphoreWaitInfo wait{};
            wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wait.semaphoreCount = 1;
            wait.pSemaphores = &waited->timeline;
            wait.pValues = &waited->value;
            const VkResult done = vkWaitSemaphores(device_.device(), &wait, timeout_ns);
            if (done == VK_TIMEOUT) {
                NoteWaited(waited->acquired, waited->timeline, waited->value, waited->owner);
                return std::nullopt;
            }
            if (done != VK_SUCCESS) return VulkanFail("vkWaitSemaphores", done);
        }
        std::uint32_t index = 0;
        TraceScope acquire(ActiveProfileTrace(), "acquire swapchain image", "present");
        const std::uint64_t acquire_start = NowNs();
        const VkResult result =
            vkAcquireNextImageKHR(device_.device(), swapchain_, timeout_ns, semaphore, VK_NULL_HANDLE, &index);
        DriverWaitTotals().acquire_ns.fetch_add(NowNs() - acquire_start, std::memory_order_relaxed);
        acquire.Arg("result", result);
        if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_ERROR_SURFACE_LOST_KHR) {
            if (result == VK_ERROR_SURFACE_LOST_KHR) surface_lost_.store(true, std::memory_order_release);
            stale_.store(true, std::memory_order_release);
            continue;
        }
        if (result == VK_TIMEOUT || result == VK_NOT_READY) return std::nullopt;
        if (result == VK_SUBOPTIMAL_KHR) {
            stale_.store(true, std::memory_order_release);
        } else if (result != VK_SUCCESS) {
            return VulkanFail("vkAcquireNextImageKHR", result);
        }
        spare_acquire_ = std::exchange(acquire_semaphores_[index], semaphore);
        return Frame{
            index,      images_[index], views_[index], format_.format, extent_, semaphore, rendered_semaphores_[index],
            generation_};
    }
    return fail(surface_lost_.load(std::memory_order_acquire)
                    ? "the window surface was lost again after it was replaced"
                    : "the swapchain stayed out of date after a rebuild");
}

void VulkanSwapchain::NoteWaited(VkSemaphore acquired, VkSemaphore timeline, std::uint64_t value,
                                 std::weak_ptr<const void> owner) {
    const std::lock_guard guard(waited_lock_);
    waited_.push_back({acquired, timeline, value, std::move(owner)});
}

bool VulkanSwapchain::SettleDrawn(std::uint64_t timeout_ns) {
    std::vector<VkSemaphore> timelines;
    std::vector<std::uint64_t> values;
    std::vector<std::shared_ptr<const void>> owners;
    {
        const std::lock_guard guard(waited_lock_);
        for (const Waited& waited : waited_) {
            std::shared_ptr<const void> owner = waited.owner.lock();
            if (owner == nullptr) continue;
            const auto known = std::ranges::find(timelines, waited.timeline);
            if (known == timelines.end()) {
                owners.push_back(std::move(owner));
                timelines.push_back(waited.timeline);
                values.push_back(waited.value);
                continue;
            }
            std::uint64_t& value = values[static_cast<std::size_t>(known - timelines.begin())];
            value = std::max(value, waited.value);
        }
    }
    if (timelines.empty()) return true;
    VkSemaphoreWaitInfo wait{};
    wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait.semaphoreCount = static_cast<std::uint32_t>(timelines.size());
    wait.pSemaphores = timelines.data();
    wait.pValues = values.data();
    return vkWaitSemaphores(device_.device(), &wait, timeout_ns) == VK_SUCCESS;
}

std::optional<VulkanSwapchain::Waited> VulkanSwapchain::TakeWaited(VkSemaphore acquired) {
    const std::lock_guard guard(waited_lock_);
    const auto found = std::ranges::find(waited_, acquired, &Waited::acquired);
    if (found == waited_.end()) return std::nullopt;
    const Waited waited = *found;
    waited_.erase(found);
    return waited;
}

Result<void> VulkanSwapchain::Present(const Frame& frame) {
    VkPresentInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    info.waitSemaphoreCount = 1;
    info.pWaitSemaphores = &frame.rendered;
    info.swapchainCount = 1;
    info.pSwapchains = &swapchain_;
    info.pImageIndices = &frame.index;
    const SurfaceCommits::Hold commits = WindowSurfaceCommits().ForPresent();
    const std::uint64_t present_start = NowNs();
    watch_.Begin(present_start);
    TraceScope present(ActiveProfileTrace(), "vkQueuePresentKHR", "present");
    const VkResult result = vkQueuePresentKHR(device_.queue(), &info);
    DriverWaitTotals().present_ns.fetch_add(NowNs() - present_start, std::memory_order_relaxed);
    present.Arg("result", result);
    watch_.End();
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || result == VK_ERROR_SURFACE_LOST_KHR) {
        if (result == VK_ERROR_SURFACE_LOST_KHR) surface_lost_.store(true, std::memory_order_release);
        stale_.store(true, std::memory_order_release);
        return {};
    }
    if (result != VK_SUCCESS) return VulkanFail("vkQueuePresentKHR", result);
    return {};
}

}  // namespace nightcap::graphics
