// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef NIGHTCAP_METAL_DEVICE_H_
#define NIGHTCAP_METAL_DEVICE_H_

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>

#include "nightcap/base/result.h"
#include "nightcap/graphics/vulkan_device.h"
#include "nightcap/metal/capabilities.h"

namespace nightcap::metal {

class BufferRecycler;
class Freer;
class TwinBook;
class SceneUpscaler;

// What every Metal object shares: the Vulkan device, its capability answers
// and the lock around its one queue. Metal lets any thread commit and
// present; a VkQueue takes one caller at a time.
class Device final {
public:
    // SDL's video subsystem must be up (see VulkanDevice).
    static Result<std::shared_ptr<Device>> Create();
    ~Device();

    BufferRecycler& recycler() const { return *recycler_; }
    TwinBook& twins() const { return *twins_; }
    Freer& freer() const { return *freer_; }
    SceneUpscaler& upscaler() const { return *upscaler_; }
    const graphics::VulkanDevice& vulkan() const { return *vulkan_; }
    VkPipelineCache pipeline_cache() const { return pipeline_cache_; }
    const DeviceCapabilities& capabilities() const { return capabilities_; }
    std::mutex& queue_lock() { return queue_lock_; }
    // Every queue submits to one Vulkan queue under queue_lock; each submit's
    // place in that order, taken under it.
    std::uint64_t NextSubmit() { return ++submits_; }
    // Copies submitted at or before this place are ordered before all later commands.
    std::uint64_t copies_ordered() const { return copies_ordered_.load(std::memory_order_relaxed); }
    void OrderCopiesBefore(std::uint64_t place) { copies_ordered_.store(place - 1, std::memory_order_relaxed); }
    // Shared buffers this large start host-backed (see host_memory.h).
    bool host_backed() const { return host_backed_; }
    // The client's upload threads make 256 KiB-1 MiB staging buffers by the
    // hundred; from VMA, each new block it pinned stalled them 5-13 ms.
    static constexpr std::uint64_t kHostBackedSmallest = std::uint64_t{256} << 10;

    std::uint64_t allocated_bytes() const { return allocated_bytes_.load(std::memory_order_relaxed); }
    void NoteAllocated(std::uint64_t bytes) { allocated_bytes_.fetch_add(bytes, std::memory_order_relaxed); }
    void NoteFreed(std::uint64_t bytes) { allocated_bytes_.fetch_sub(bytes, std::memory_order_relaxed); }

private:
    Device() = default;

    std::unique_ptr<graphics::VulkanDevice> vulkan_;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    DeviceCapabilities capabilities_;
    std::mutex queue_lock_;
    std::uint64_t submits_ = 0;
    std::atomic<std::uint64_t> copies_ordered_{0};
    std::atomic<std::uint64_t> allocated_bytes_{0};
    bool host_backed_ = false;
    std::unique_ptr<BufferRecycler> recycler_;
    std::unique_ptr<TwinBook> twins_;
    std::unique_ptr<Freer> freer_;
    // Declared last: its Vulkan objects go before the device.
    std::unique_ptr<SceneUpscaler> upscaler_;
};

// Runs on the creating thread once each Device is ready, before Create returns.
using DeviceCreatedHook = std::function<void(Device&)>;
void SetDeviceCreatedHook(DeviceCreatedHook hook);

}

#endif
