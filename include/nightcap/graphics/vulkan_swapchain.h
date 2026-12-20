// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_GRAPHICS_VULKAN_SWAPCHAIN_H_
#define NIGHTCAP_GRAPHICS_VULKAN_SWAPCHAIN_H_

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "nightcap/base/result.h"
#include "nightcap/graphics/vulkan_device.h"

struct SDL_Window;

namespace nightcap::graphics {

// CAMetalLayer's default is BGRA8Unorm, so that comes first; else the
// surface's first format. `formats` is not empty.
VkSurfaceFormatKHR PickSurfaceFormat(std::span<const VkSurfaceFormatKHR> formats);

VkExtent2D PickExtent(const VkSurfaceCapabilitiesKHR& capabilities, VkExtent2D window_pixels);

VkCompositeAlphaFlagBitsKHR PickCompositeAlpha(VkCompositeAlphaFlagsKHR supported);

// Notices a present that does not return. A blocked vkQueuePresentKHR cannot
// be cancelled, so this only reports it; another thread polls TakeStall.
class PresentWatch final {
public:
    static constexpr std::uint64_t kStallNs = 5'000'000'000ULL;

    void Begin(std::uint64_t now_ns) { started_ns_.store(now_ns == 0 ? 1 : now_ns, std::memory_order_release); }
    void End() { started_ns_.store(0, std::memory_order_release); }

    std::optional<std::uint64_t> TakeStall(std::uint64_t now_ns);

private:
    std::atomic<std::uint64_t> started_ns_{0};
    std::atomic<std::uint64_t> reported_ns_{0};
};

struct DriverWaits {
    std::atomic<std::uint64_t> acquire_ns{0}, submit_ns{0}, present_ns{0};
};
DriverWaits& DriverWaitTotals();
std::uint64_t SteadyNowNs();

class VulkanSwapchain final {
public:
    struct Frame {
        std::uint32_t index = 0;
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkExtent2D extent{};
        // Signalled when the image is ready; the submit that draws must wait on it.
        VkSemaphore acquired = VK_NULL_HANDLE;
        // That submit signals this one; Present waits on it. One per image: a
        // shared one could be signalled while an earlier present still holds it.
        VkSemaphore rendered = VK_NULL_HANDLE;
        // The rebuild this frame belongs to; see generation().
        std::uint64_t generation = 0;
    };

    static Result<std::unique_ptr<VulkanSwapchain>> Create(const VulkanDevice& device, SDL_Window* window);
    ~VulkanSwapchain();

    VulkanSwapchain(const VulkanSwapchain&) = delete;
    VulkanSwapchain& operator=(const VulkanSwapchain&) = delete;

    // The window's size in pixels, from its resize events.
    void SetPixelSize(std::uint32_t width, std::uint32_t height);
    void SetSubmitLock(std::mutex* lock) { submit_lock_ = lock; }

    static constexpr std::uint64_t kAcquireTimeoutNs = 1'000'000'000ULL;

    // Empty while no image can be had. Every frame returned must be presented.
    Result<std::optional<Frame>> Acquire(std::uint64_t timeout_ns = kAcquireTimeoutNs);
    // Non-blocking acquire on the current swapchain generation only; never rebuilds.
    Result<std::optional<Frame>> TryAcquireSameGeneration();
    Result<void> Present(const Frame& frame);
    // The submit that waits on a frame's `acquired` semaphore signals `value`
    // on `timeline`. Acquire reuses the semaphore only once that is reached.
    // `owner` destroys the timeline, and only after every value it signals is reached.
    void NoteWaited(VkSemaphore acquired, VkSemaphore timeline, std::uint64_t value, std::weak_ptr<const void> owner);
    // Waits until every submit that drew into an image has finished; false on timeout.
    bool SettleDrawn(std::uint64_t timeout_ns);

    VkFormat format() const { return format_.format; }
    VkExtent2D extent() const { return extent_; }
    // The size set with SetPixelSize; extent() differs from it where the surface fixes its own size (X11).
    VkExtent2D pixel_size() const {
        return {pixel_width_.load(std::memory_order_acquire), pixel_height_.load(std::memory_order_acquire)};
    }
    VkImageUsageFlags usage() const { return usage_; }
    VkPresentModeKHR present_mode() const { return present_mode_; }
    PresentWatch& watch() { return watch_; }
    // Counts rebuilds. A frame from an earlier one names images that no
    // longer exist and must not be drawn to or presented.
    std::uint64_t generation() const { return generation_; }
    bool stale() const { return stale_.load(std::memory_order_acquire); }
    std::uint32_t hold_limit() const;

private:
    VulkanSwapchain(const VulkanDevice& device, SDL_Window* window) : device_(device), window_(window) {}

    // False when the window has no area; the old swapchain is kept.
    Result<bool> Rebuild();
    void DestroyImages();
    Result<void> OpenSurface();
    // After VK_ERROR_SURFACE_LOST_KHR: drops the swapchain and the surface and
    // opens a new surface on the same window.
    Result<void> ReplaceSurface();

    const VulkanDevice& device_;
    SDL_Window* window_;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkSurfaceFormatKHR format_{};
    VkExtent2D extent_{};
    VkImageUsageFlags usage_ = 0;
    VkPresentModeKHR present_mode_ = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<VkImage> images_;
    std::vector<VkImageView> views_;
    // Each image's last acquire semaphore, and a spare for the next acquire.
    // An image coming back does not prove the submit that waited on its last
    // semaphore has finished, so the spare waits for that submit first.
    std::vector<VkSemaphore> acquire_semaphores_;
    VkSemaphore spare_acquire_ = VK_NULL_HANDLE;
    std::vector<VkSemaphore> extra_spares_;
    std::size_t extra_spare_next_ = 0;
    struct Waited {
        VkSemaphore acquired = VK_NULL_HANDLE;
        VkSemaphore timeline = VK_NULL_HANDLE;
        std::uint64_t value = 0;
        std::weak_ptr<const void> owner;
    };
    std::mutex waited_lock_;
    std::vector<Waited> waited_;
    std::optional<Waited> TakeWaited(VkSemaphore acquired);
    std::vector<VkSemaphore> rendered_semaphores_;
    std::uint64_t generation_ = 0;
    std::uint32_t surface_min_images_ = 0;
    std::atomic<std::uint32_t> pixel_width_{0};
    std::atomic<std::uint32_t> pixel_height_{0};
    std::atomic<bool> stale_{true};
    std::atomic<bool> surface_lost_{false};
    std::mutex* submit_lock_ = nullptr;
    PresentWatch watch_;
};

}

#endif
