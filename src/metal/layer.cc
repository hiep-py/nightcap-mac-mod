// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nightcap/metal/layer.h"

#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <string>
#include <utility>
#include <vector>

#include "command_state.h"
#include "hd530_mods.h"
#include "present_pacing.h"
#include "render_scale.h"
#include "nightcap/base/fg_mouse.h"
#include "nightcap/graphics/pacing.h"
#include "nightcap/graphics/surface_commits.h"
#include "nightcap/graphics/vulkan_present_mode.h"
#include "nightcap/perf/trace.h"
#include "nightcap/upscale/framegen.h"

namespace nightcap::metal {
namespace {

void RecordProfiledFrame(perf::TraceWriter* trace, std::uint64_t present_start_ns) {
    static std::atomic<std::uint64_t> previous_start_ns{0};
    static perf::FrameCpuSampler cpu_sampler;
    const std::uint64_t previous = previous_start_ns.exchange(present_start_ns, std::memory_order_relaxed);
    if (previous != 0 && present_start_ns > previous) {
        trace->Counter("frame interval (ms)", present_start_ns, static_cast<double>(present_start_ns - previous) / 1e6);
    }
    trace->Counter("draws", present_start_ns,
                   static_cast<double>(DrawCounter().exchange(0, std::memory_order_relaxed)));
    perf::FrameCpuSample cpu;
    if (cpu_sampler.Sample(static_cast<std::uint64_t>(pthread_self()), perf::TraceThreadCpuNanos(),
                           perf::TraceProcessCpuNanos(), &cpu)) {
        trace->Counter("process cpu (ms)", present_start_ns, cpu.process_ms);
        if (cpu.has_thread) trace->Counter("present thread cpu (ms)", present_start_ns, cpu.thread_ms);
    }
}

struct FrameWindow {
    std::mutex lock;
    std::array<std::uint32_t, 101> histogram{};
    std::uint64_t previous_ns = 0, window_start_ns = 0, frames = 0, slow = 0, hitches = 0;
    double worst_ms = 0;

    void Clear(std::uint64_t start_ns) {
        histogram.fill(0);
        window_start_ns = start_ns;
        frames = slow = hitches = 0;
        worst_ms = 0;
    }
};

FrameWindow& Window() {
    static auto* const window = new FrameWindow;
    return *window;
}

void SummarizeFrame(std::uint64_t now_ns) {
    constexpr std::uint64_t kWindowNs = 60'000'000'000ULL;
    FrameWindow& w = Window();
    auto& [lock, histogram, previous_ns, window_start_ns, frames, slow, hitches, worst_ms] = w;
    const std::lock_guard guard(lock);
    if (previous_ns == 0) {
        previous_ns = window_start_ns = now_ns;
        return;
    }
    const double ms = static_cast<double>(now_ns - previous_ns) / 1e6;
    previous_ns = now_ns;
    ++frames;
    ++histogram[std::min<std::size_t>(static_cast<std::size_t>(ms), 100)];
    if (ms > 12.5) ++slow;
    if (ms > 33.4) ++hitches;
    worst_ms = std::max(worst_ms, ms);
    if (now_ns - window_start_ns < kWindowNs) return;
    const auto percentile = [&](double p) {
        const auto target = static_cast<std::uint64_t>(p * static_cast<double>(frames));
        std::uint64_t seen = 0;
        std::array<char, 16> text{};
        for (std::size_t i = 0; i + 1 < histogram.size(); ++i) {
            seen += histogram[i];
            if (seen > target) {
                std::snprintf(text.data(), text.size(), "<%ums", static_cast<unsigned char>(i + 1));
                return text;
            }
        }
        std::snprintf(text.data(), text.size(), ">=%ums", static_cast<unsigned char>(histogram.size() - 1));
        return text;
    };
    const double seconds = static_cast<double>(now_ns - window_start_ns) / 1e9;
    std::fprintf(
        stderr,
        "[frames] %.0fs: %llu frames, %.0f fps, p50 %s p99 %s, over 12.5ms %.1f%%, over 33ms %llu, worst %.0fms\n",
        seconds, static_cast<unsigned long long>(frames), static_cast<double>(frames) / seconds, percentile(0.5).data(),
        percentile(0.99).data(), 100.0 * static_cast<double>(slow) / static_cast<double>(frames),
        static_cast<unsigned long long>(hitches), worst_ms);
    const EncodeCounts c = EncodeTotalsNow().Take();
    const auto per = [&](std::uint64_t n) { return static_cast<double>(n) / static_cast<double>(frames); };
    std::fprintf(stderr,
                 "[encode] per frame: %.0f draws (%.0f depth-only), %.1f passes (%.1f depth-only) %.1f splits, "
                 "state %.0f sent %.0f skipped, sets %.0f bound "
                 "%.0f skipped %.1f written (%llu cached), pushes %.0f sent %.0f skipped, "
                 "%.0f with a buffer-set bind (%.0f buffer-set binds)\n",
                 per(c.draws), per(c.depth_draws), per(c.passes), per(c.depth_passes), per(c.splits),
                 per(c.state_calls), per(c.state_skipped), per(c.set_binds), per(c.set_skipped), per(c.set_writes),
                 static_cast<unsigned long long>(CachedDescriptorSets()), per(c.pushes), per(c.push_skipped),
                 per(c.pushes_with_buffer_set), per(c.buffer_set_binds));
    if (const std::optional<EncodeThreadCost> thread = TakeEncodeThreadCost()) {
        std::fprintf(stderr, "[encode] thread per frame: replay %.0fus, throttled %.0fus, peak backlog %llu chunks\n",
                     per(thread->replay_ns) / 1e3, per(thread->throttled_ns) / 1e3,
                     static_cast<unsigned long long>(thread->peak_backlog));
    }
    graphics::DriverWaits& waits = graphics::DriverWaitTotals();
    const auto us = [&](std::atomic<std::uint64_t>& ns) {
        return per(ns.exchange(0, std::memory_order_relaxed)) / 1e3;
    };
    const double acquire_us = us(waits.acquire_ns), submit_us = us(waits.submit_ns), present_us = us(waits.present_ns);
    std::fprintf(stderr, "[driver] per frame: acquire %.0fus, submit %.0fus, present %.0fus, frame %.0fus\n",
                 acquire_us, submit_us, present_us, 1e6 * seconds / static_cast<double>(frames));
    w.Clear(now_ns);
}

thread_local bool t_present_thread = false;

class Presenter final {
public:
    static Presenter& Get() {
        static auto* const presenter = new Presenter();
        return *presenter;
    }

    Result<void> Queue(std::shared_ptr<Layer::Drawable> drawable) {
        std::unique_lock guard(lock_);
        if (pending_ != nullptr && !stopped_) {
            const graphics::pacing::Timed timed(graphics::pacing::Wait::kPresentQueue);
            changed_.wait(guard, [&] { return pending_ == nullptr || stopped_; });
        }
        if (!stopped_) {
            pending_ = std::move(drawable);
            pending_->queued = true;
            queued_ns_ = graphics::pacing::Now();
        }
        changed_.notify_all();
        return std::exchange(failure_, Result<void>{});
    }

    void Drain() {
        std::unique_lock guard(lock_);
        changed_.wait(guard, [&] { return (pending_ == nullptr && !busy_) || stopped_; });
    }

    void AwaitTaken(const Layer::Drawable& drawable) {
        std::unique_lock guard(lock_);
        changed_.wait(guard, [&] { return !drawable.queued || drawable.taken || stopped_; });
    }

    bool HasPending() {
        const std::lock_guard guard(lock_);
        return pending_ != nullptr;
    }

    bool WaitUnlessPending(std::uint64_t wait_ns) {
        std::unique_lock guard(lock_);
        if (pending_ != nullptr || stopped_) return false;
        changed_.wait_for(guard, std::chrono::nanoseconds(wait_ns),
                          [&] { return pending_ != nullptr || stopped_; });
        return pending_ == nullptr && !stopped_;
    }

private:
    Presenter() {
        std::atexit([] { Get().Stop(); });
        thread_ = std::thread([this] { Run(); });
    }

    void Stop() {
        {
            const std::lock_guard guard(lock_);
            stopped_ = true;
            pending_.reset();
        }
        changed_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    void Run() {
        pthread_setname_np(pthread_self(), "nightcap-present");
        t_present_thread = true;
        for (;;) {
            std::shared_ptr<Layer::Drawable> drawable;
            std::uint64_t queued_ns = 0;
            {
                std::unique_lock guard(lock_);
                changed_.wait(guard, [&] { return pending_ != nullptr || stopped_; });
                if (stopped_) return;
                drawable = std::move(pending_);
                drawable->taken = true;
                queued_ns = queued_ns_;
                busy_ = true;
                changed_.notify_all();
                std::uint64_t due_ns = drawable->present_at_ns;
                const std::uint64_t now_ns = graphics::pacing::Now();
                if (drawable->min_interval_ns > 0) {
                    due_ns = MinimumDurationDue(due_ns, drawable->min_interval_ns, last_slot_ns_, last_present_ns_);
                }
                last_slot_ns_ = drawable->min_interval_ns > 0 ? due_ns : 0;
                if (due_ns > now_ns) {
                    const auto until = std::chrono::steady_clock::now() +
                                       std::chrono::nanoseconds(std::min(due_ns - now_ns, kLongestHoldNs));
                    changed_.wait_until(guard, until, [&] { return stopped_; });
                    if (stopped_) return;
                }
            }
            const std::uint64_t started_ns = graphics::pacing::Now();
            Result<void> shown = drawable->layer->Present(*drawable);
            const std::uint64_t shown_ns = graphics::pacing::Now();
            last_present_ns_ = shown_ns;
            graphics::pacing::Presented(queued_ns, started_ns, shown_ns);
            for (const std::function<void(bool)>& handler : std::exchange(drawable->presented, {}))
                handler(static_cast<bool>(shown));
            if (!shown) std::fprintf(stderr, "  [metal] present: %s\n", shown.error().message.c_str());
            drawable.reset();
            {
                const std::lock_guard guard(lock_);
                busy_ = false;
                if (!shown && failure_) failure_ = std::move(shown);
            }
            changed_.notify_all();
        }
    }

    std::mutex lock_;
    std::condition_variable changed_;
    static constexpr std::uint64_t kLongestHoldNs = 100'000'000;
    std::shared_ptr<Layer::Drawable> pending_;
    std::uint64_t queued_ns_ = 0;
    std::uint64_t last_present_ns_ = 0;
    std::uint64_t last_slot_ns_ = 0;
    Result<void> failure_;
    bool busy_ = false;
    bool stopped_ = false;
    std::thread thread_;
};

}

Result<void> Layer::QueuePresent(std::shared_ptr<Drawable> drawable) {
    return Presenter::Get().Queue(std::move(drawable));
}
void Layer::DrainPresents() { Presenter::Get().Drain(); }
bool Layer::OnPresentThread() { return t_present_thread; }
void Layer::DrainFrames() {
    if (OnPresentThread()) return;
    DrainEncodeThread();
    DrainPresents();
}
void Layer::AwaitTaken(const Drawable& drawable) { Presenter::Get().AwaitTaken(drawable); }

Result<std::shared_ptr<Layer>> Layer::Create(std::shared_ptr<Device> device, SDL_Window* window) {
    if (window == nullptr) return fail("a Metal layer needs a window");
    NIGHTCAP_TRY(swapchain, graphics::VulkanSwapchain::Create(device->vulkan(), window));
    if (!FindMetalFormat(swapchain->format())) {
        return fail("the window's surface format " + std::to_string(swapchain->format()) +
                    " has no Metal pixel format");
    }
    std::shared_ptr<Layer> out(new Layer());
    out->window_ = window;
    out->device_ = std::move(device);
    swapchain->SetSubmitLock(&out->device_->queue_lock());
    out->swapchain_ = std::move(swapchain);
    graphics::WindowSurfaceCommits().SetSettler(
        [](void* context, std::uint64_t timeout_ns) {
            return static_cast<graphics::VulkanSwapchain*>(context)->SettleDrawn(timeout_ns);
        },
        out->swapchain_.get());
    return out;
}

void Layer::Close() {
    {
        const std::lock_guard close_guard(close_lock_);
        closing_.store(true, std::memory_order_release);
    }
    close_cv_.notify_all();
    DrainEncodeThread();
    DrainPresents();
    const std::lock_guard guard(lock_);
    {
        const std::lock_guard queue(device_->queue_lock());
        framegen_.reset();
        overlay_.reset();
        scaler_.reset();
    }
    swapchain_.reset();
    window_ = nullptr;
}

void Layer::SetDrawableSize(std::uint32_t width, std::uint32_t height) {
    NoteScreenSize(width, height);
    const std::lock_guard guard(lock_);
    if (swapchain_ != nullptr) swapchain_->SetPixelSize(width, height);
}

Layer::Drawable::~Drawable() {
    if (layer != nullptr) layer->Return(*this);
}

Result<std::shared_ptr<Layer::Drawable>> Layer::NextDrawable(bool wait) {
    perf::TraceScope scope(perf::ActiveProfileTrace(), "next drawable", "present");
    const graphics::pacing::Timed timed(graphics::pacing::Wait::kDrawable);
    using Clock = std::chrono::steady_clock;
    const Clock::time_point deadline =
        Clock::now() + std::chrono::nanoseconds(graphics::VulkanSwapchain::kAcquireTimeoutNs);
    bool rebuilding = false;
    {
        const std::lock_guard guard(lock_);
        rebuilding = swapchain_ != nullptr && swapchain_->stale();
    }
    if (rebuilding) DrainFrames();
    for (;;) {
        std::uint32_t limit = 0;
        {
            const std::lock_guard guard(lock_);
            if (swapchain_ == nullptr) return std::shared_ptr<Drawable>();
            const auto left = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - Clock::now()).count();
            const bool may_block = MayBlockOnAcquire();
            const std::uint64_t wait_ns = wait && may_block && left > 0 ? static_cast<std::uint64_t>(left) : 0;
            NIGHTCAP_TRY(frame, swapchain_->Acquire(wait_ns));
            if (frame) return Wrap(*frame);
            if (!wait) return std::shared_ptr<Drawable>();
            if (may_block || left <= 0) {
                if (Clock::now() >= deadline) {
                    std::fprintf(
                        stderr, "  [metal] nextDrawable: no image within %llu ms\n",
                        static_cast<unsigned long long>(graphics::VulkanSwapchain::kAcquireTimeoutNs / 1'000'000));
                }
                return std::shared_ptr<Drawable>();
            }
            limit = swapchain_->hold_limit();
        }
        std::unique_lock held(held_lock_);
        held_changed_.wait_until(held, deadline, [&] { return held_ < limit; });
    }
}

bool Layer::MayBlockOnAcquire() {
    const std::lock_guard held(held_lock_);
    if (held_generation_ != swapchain_->generation()) {
        held_generation_ = swapchain_->generation();
        held_ = 0;
    }
    return held_ < swapchain_->hold_limit();
}

std::shared_ptr<Layer::Drawable> Layer::Wrap(const graphics::VulkanSwapchain::Frame& frame) {
    {
        const std::lock_guard held(held_lock_);
        if (held_generation_ != frame.generation) {
            held_generation_ = frame.generation;
            held_ = 0;
        }
        ++held_;
    }
    auto drawable = std::make_shared<Drawable>();
    drawable->layer = shared_from_this();
    drawable->frame = frame;
    VkImage image = frame.image;
    VkImageView view = frame.view;
    VkExtent2D extent = frame.extent;
    if (const std::optional<graphics::PresentScaler::Target> target = ScaledTarget(frame)) {
        image = target->image;
        view = target->view;
        extent = target->extent;
        drawable->scaled = true;
    }
    drawable->texture = Texture::WrapSwapchainImage(image, view, frame.acquired, *FindMetalFormat(frame.format), extent,
                                                    drawable->layer, frame.generation);
    return drawable;
}

std::optional<graphics::PresentScaler::Target> Layer::ScaledTarget(const graphics::VulkanSwapchain::Frame& frame) {
    const VkExtent2D wanted = swapchain_->pixel_size();
    if (scaler_failed_ || wanted.width == 0 || wanted.height == 0 ||
        (wanted.width == frame.extent.width && wanted.height == frame.extent.height)) {
        return std::nullopt;
    }
    if (scaler_ == nullptr) {
        Result<std::unique_ptr<graphics::PresentScaler>> made =
            graphics::PresentScaler::Create(device_->vulkan(), *swapchain_);
        if (!made) {
            std::fprintf(stderr, "  [metal] drawableSize stays the window's: %s\n", made.error().message.c_str());
            scaler_failed_ = true;
            return std::nullopt;
        }
        scaler_ = std::move(*made);
        std::fprintf(stderr,
                     "  [metal] the window fixes its size; drawables are drawn at %ux%u and scaled into %ux%u, one "
                     "extra image per window image\n",
                     wanted.width, wanted.height, frame.extent.width, frame.extent.height);
    }
    Result<graphics::PresentScaler::Target> target = scaler_->TargetFor(frame, wanted);
    if (!target) {
        std::fprintf(stderr, "  [metal] drawableSize stays the window's: %s\n", target.error().message.c_str());
        scaler_failed_ = true;
        return std::nullopt;
    }
    return *target;
}

void Layer::Return(const Drawable& drawable) {
    if (drawable.returned.exchange(true)) return;
    {
        const std::lock_guard held(held_lock_);
        if (drawable.frame.generation != held_generation_ || held_ == 0) return;
        --held_;
    }
    held_changed_.notify_all();
}

bool Layer::IsLive(std::uint64_t generation) {
    const std::lock_guard guard(lock_);
    return swapchain_ != nullptr && generation == swapchain_->generation();
}

void Layer::Waited(VkSemaphore acquired, VkSemaphore timeline, std::uint64_t value, std::weak_ptr<const void> owner) {
    const std::lock_guard guard(lock_);
    if (swapchain_ != nullptr) swapchain_->NoteWaited(acquired, timeline, value, std::move(owner));
}

Result<void> Layer::Present(const Drawable& drawable) {
    perf::TraceWriter* const trace = perf::ActiveProfileTrace();
    const std::uint64_t presented_ns = perf::TraceClockNanos();
    SummarizeFrame(presented_ns);
    if (trace != nullptr) RecordProfiledFrame(trace, presented_ns);
    perf::TraceScope scope(trace, "present drawable", "present");
    std::unique_lock<std::recursive_mutex> guard(lock_);
    struct Returned {
        Layer* layer;
        const Drawable& drawable;
        ~Returned() { layer->Return(drawable); }
    } returned{this, drawable};
    if (!drawable.texture->IsLive()) return fail("the drawable's image is gone");
    std::unique_lock<std::mutex> queue(device_->queue_lock());
    graphics::VulkanSwapchain::Frame frame = drawable.frame;
    if (drawable.scaled) {
        Result<VkSemaphore> scaled = scaler_ != nullptr ? scaler_->Scale(frame) : fail("the scaler was dropped");
        if (scaled) {
            frame.rendered = *scaled;
        } else {
            // The image is still presented, unscaled, so it goes back to the swapchain. Later drawables take the
            // window's size instead of failing every frame.
            std::fprintf(stderr, "  [metal] scaling the drawable: %s\n", scaled.error().message.c_str());
            if (scaler_ != nullptr) scaler_failed_ = true;
        }
    } else if (scaler_ != nullptr) {
        // Back at the window's size: free the scaler's images. Waits for the queue once.
        scaler_.reset();
    }
    if (!overlay_failed_) {
        if (const std::shared_ptr<const graphics::OverlayFrame> shown =
                graphics::OverlayCompositor::Showing(window_, frame.extent)) {
            DrawOverlay(frame, *shown);
        }
    }
    if (GetHd530Mods().framegen && !framegen_failed_ && !closing_.load(std::memory_order_acquire)) {
        if ((swapchain_->usage() & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
            std::fprintf(stderr, "[nightcap-mod] Nightcap-FG off: swapchain lacks TRANSFER_SRC\n");
            framegen_failed_ = true;
        } else {
            if (framegen_ == nullptr) {
                Result<std::unique_ptr<upscale::FrameGen>> made = upscale::FrameGen::Create(device_->vulkan());
                if (!made) {
                    std::fprintf(stderr, "[nightcap-mod] Nightcap-FG off: %s\n", made.error().message.c_str());
                    framegen_failed_ = true;
                } else {
                    framegen_ = std::move(*made);
                }
            }
            if (framegen_ != nullptr) {
                if (fg_generation_ != frame.generation) {
                    framegen_->Reset();
                    fg_generation_ = frame.generation;
                }
                const std::uint64_t now_ns = graphics::SteadyNowNs();
                bool scene_cut = false;
                if (fg_last_real_ns_ != 0 && now_ns > fg_last_real_ns_) {
                    const std::uint64_t dt = now_ns - fg_last_real_ns_;
                    if (dt > 200'000'000ULL) {
                        scene_cut = true;
                    } else {
                        const double clamped = std::clamp(static_cast<double>(dt), 8'000'000.0, 66'000'000.0);
                        fg_ema_interval_ns_ = 0.75 * fg_ema_interval_ns_ + 0.25 * clamped;
                    }
                }
                fg_last_real_ns_ = now_ns;
                const FrameGenCamera cam = TakeFrameGenCamera();
                if (cam.valid && cam.reset) scene_cut = true;

                // Online SDL3 mouse-to-UV camera calibration for SpaceWarp.
                const auto [cal_dx, cal_dy] = fg_mouse::TakeCalDelta();
                if (cam.valid && !cam.reset) {
                    const float z = 0.996F;
                    const auto& m = cam.clip_to_previous;
                    const float mx = m[8] * z + m[12];
                    const float my = m[9] * z + m[13];
                    const float mw = m[11] * z + m[15];
                    if (std::abs(mw) > 1.0e-5F) {
                        const float cx = 0.5F * (mx / mw);
                        const float cy = -0.5F * (my / mw);
                        if (std::abs(cal_dx) > 3.0F && std::abs(cx) > 0.0008F) {
                            const float ratio = std::clamp(cx / cal_dx, -0.008F, 0.008F);
                            fg_uv_per_mouse_x_ =
                                fg_mouse_calibrated_ ? (0.85F * fg_uv_per_mouse_x_ + 0.15F * ratio) : ratio;
                            fg_mouse_calibrated_ = true;
                        }
                        if (std::abs(cal_dy) > 3.0F && std::abs(cy) > 0.0008F) {
                            const float ratio = std::clamp(cy / cal_dy, -0.008F, 0.008F);
                            fg_uv_per_mouse_y_ =
                                fg_mouse_calibrated_ ? (0.85F * fg_uv_per_mouse_y_ + 0.15F * ratio) : ratio;
                            fg_mouse_calibrated_ = true;
                        }
                    }
                }

                const Hd530Mods::FgMode mode = GetHd530Mods().fg_mode;
                const char* mode_label = mode == Hd530Mods::FgMode::kSpaceWarp ? "spacewarp"
                                       : mode == Hd530Mods::FgMode::kMulti3x   ? "3x"
                                       : mode == Hd530Mods::FgMode::kAuto4x    ? "4x"
                                                                               : "dlss";
                if (!fg_logged_split_ && cam.pure3d_view != VK_NULL_HANDLE && cam.depth_view != VK_NULL_HANDLE) {
                    fg_logged_split_ = true;
                    std::fprintf(stderr,
                                 "[nightcap-mod] Nightcap-FG v2: Split-Layer Pure-3D (%ux%u) + "
                                 "Real 3D Depth (%ux%u) active [mode=%s]\n",
                                 cam.pure3d_extent.width, cam.pure3d_extent.height, cam.depth_extent.width,
                                 cam.depth_extent.height, mode_label);
                }

                const upscale::FrameGenCamera fg_in{
                    cam.clip_to_previous, cam.reset, cam.valid,
                    cam.pure3d_view, cam.pure3d_extent,
                    cam.depth_view, cam.depth_extent,
                    cam.pure3d_keep, cam.depth_keep};

                const auto record_fg_stats = [&](bool generated, bool acq_miss) {
                    ++fg_real_count_;
                    if (generated) {
                        ++fg_gen_count_;
                    } else if (acq_miss) {
                        ++fg_skip_acq_;
                    } else {
                        ++fg_skip_cut_;
                    }
                    if (framegen_->last_gpu_ms() > 0.0) {
                        fg_gpu_ms_sum_ += framegen_->last_gpu_ms();
                        ++fg_gpu_samples_;
                    }
                    if (fg_win_start_ns_ == 0) fg_win_start_ns_ = now_ns;
                    if (now_ns - fg_win_start_ns_ >= 10'000'000'000ULL) {
                        const double sec = static_cast<double>(now_ns - fg_win_start_ns_) / 1e9;
                        const double real_fps = static_cast<double>(fg_real_count_) / sec;
                        const double out_fps = static_cast<double>(fg_real_count_ + fg_gen_count_) / sec;
                        const double avg_ms =
                            fg_gpu_samples_ > 0 ? fg_gpu_ms_sum_ / static_cast<double>(fg_gpu_samples_) : 0.0;
                        std::fprintf(stderr,
                                     "[nightcap-mod] FrameGen(%s): %.1fs real %.1f fps -> out %.1f fps "
                                     "(+%llu gen, skip acq=%llu cut=%llu), fg_gpu %.2f ms\n",
                                     mode_label, sec, real_fps, out_fps,
                                     static_cast<unsigned long long>(fg_gen_count_),
                                     static_cast<unsigned long long>(fg_skip_acq_),
                                     static_cast<unsigned long long>(fg_skip_cut_), avg_ms);
                        fg_win_start_ns_ = now_ns;
                        fg_real_count_ = fg_gen_count_ = fg_skip_acq_ = fg_skip_cut_ = fg_gpu_samples_ = 0;
                        fg_gpu_ms_sum_ = 0.0;
                    }
                };

                const auto wait_ns_unlocked = [&](std::uint64_t wait_ns) -> bool {
                    if (wait_ns < 500'000ULL) return !Presenter::Get().HasPending();
                    queue.unlock();
                    guard.unlock();
                    const bool keep_waiting = Presenter::Get().WaitUnlessPending(wait_ns);
                    guard.lock();
                    queue.lock();
                    return keep_waiting && !closing_.load(std::memory_order_acquire) && swapchain_ != nullptr &&
                           drawable.texture->IsLive();
                };

                const auto wait_pacing_ns = [&](std::uint64_t wait_ns) -> bool {
                    if (wait_ns < 500'000ULL) return !closing_.load(std::memory_order_acquire);
                    queue.unlock();
                    guard.unlock();
                    {
                        std::unique_lock close_lk(close_lock_);
                        close_cv_.wait_for(close_lk, std::chrono::nanoseconds(wait_ns),
                                           [&] { return closing_.load(std::memory_order_acquire); });
                    }
                    guard.lock();
                    queue.lock();
                    return !closing_.load(std::memory_order_acquire) && swapchain_ != nullptr &&
                           drawable.texture->IsLive();
                };

                const bool had_prev = framegen_->has_prev();

                if (mode == Hd530Mods::FgMode::kSpaceWarp) {
                    // Zero-latency extrapolation: present REAL frame N immediately (0 ms delay)!
                    Result<upscale::FrameGenOutput> fg_out =
                        framegen_->Process(frame, std::nullopt, fg_in, scene_cut, 0.5F, /*compute_flow=*/true);
                    if (!fg_out) {
                        std::fprintf(stderr, "[nightcap-mod] Nightcap-FG off: %s\n", fg_out.error().message.c_str());
                        framegen_.reset();
                        framegen_failed_ = true;
                        return swapchain_->Present(frame);
                    }
                    frame.rendered = fg_out->real_ready;
                    const Result<void> real_shown = swapchain_->Present(frame);
                    fg_mouse::ResetLiveDelta();

                    bool sw_gen = false;
                    bool sw_acq_miss = false;
                    if (had_prev && !scene_cut) {
                        const std::uint64_t elapsed_ns = graphics::SteadyNowNs() - now_ns;
                        const std::uint64_t target_half_ns = std::clamp<std::uint64_t>(
                            static_cast<std::uint64_t>(fg_ema_interval_ns_ * 0.48), 2'000'000ULL, 15'000'000ULL);
                        const std::uint64_t wait_ns =
                            target_half_ns > elapsed_ns ? target_half_ns - elapsed_ns : 0ULL;
                        if (wait_ns_unlocked(wait_ns) && !Presenter::Get().HasPending()) {
                            const auto [live_dx, live_dy] = fg_mouse::TakeLiveDelta();
                            const std::array<float, 2> mouse_mv =
                                fg_mouse_calibrated_
                                    ? std::array<float, 2>{std::clamp(live_dx * fg_uv_per_mouse_x_, -0.10F, 0.10F),
                                                           std::clamp(live_dy * fg_uv_per_mouse_y_, -0.10F, 0.10F)}
                                    : std::array<float, 2>{0.0F, 0.0F};
                            Result<std::optional<graphics::VulkanSwapchain::Frame>> extra =
                                swapchain_->TryAcquireSameGeneration();
                            if (extra && *extra) {
                                Result<upscale::FrameGenOutput> ex_out =
                                    framegen_->SynthesizeExtra(**extra, 0.5F, /*extrapolate=*/true, mouse_mv);
                                if (ex_out && ex_out->generated) {
                                    swapchain_->NoteWaited((*extra)->acquired, ex_out->timeline,
                                                           ex_out->timeline_value, ex_out->timeline_owner);
                                    (*extra)->rendered = ex_out->fg_ready;
                                    (void)swapchain_->Present(**extra);
                                    sw_gen = true;
                                }
                            } else {
                                sw_acq_miss = true;
                            }
                        }
                    }
                    record_fg_stats(sw_gen, sw_acq_miss);
                    return real_shown;
                }

                // Mode A ("dlss"), Adaptive 3x ("3x"), or Auto-60 1x/2x/3x/4x ("4x").
                int mult = 2;
                if (mode == Hd530Mods::FgMode::kAuto4x) {
                    if (fg_ema_interval_ns_ <= 18'200'000.0) mult = 1;       // >= 55 real FPS
                    else if (fg_ema_interval_ns_ <= 33'300'000.0) mult = 2;  // 30-55 real FPS
                    else if (fg_ema_interval_ns_ <= 50'000'000.0) mult = 3;  // 20-30 real FPS
                    else mult = 4;                                           // < 20 real FPS
                } else if (mode == Hd530Mods::FgMode::kMulti3x) {
                    if (fg_ema_interval_ns_ <= 17'200'000.0) mult = 1;
                    else if (fg_ema_interval_ns_ > 27'500'000.0) mult = 3;
                    else mult = 2;
                }
                const bool want_sleep = mult <= 1;
                const float first_alpha = want_sleep ? 0.5F : (1.0F / static_cast<float>(mult));

                std::optional<graphics::VulkanSwapchain::Frame> fg_frame;
                if (!want_sleep && had_prev && !scene_cut) {
                    Result<std::optional<graphics::VulkanSwapchain::Frame>> extra =
                        swapchain_->TryAcquireSameGeneration();
                    if (extra) fg_frame = *extra;
                }
                Result<upscale::FrameGenOutput> fg_out =
                    framegen_->Process(frame, fg_frame, fg_in, scene_cut, first_alpha, /*compute_flow=*/false);
                if (!fg_out) {
                    std::fprintf(stderr, "[nightcap-mod] Nightcap-FG off: %s\n", fg_out.error().message.c_str());
                    framegen_.reset();
                    framegen_failed_ = true;
                } else {
                    frame.rendered = fg_out->real_ready;
                    std::uint64_t gen_this_frame = fg_out->generated ? 1ULL : 0ULL;
                    const bool acq_miss = !want_sleep && had_prev && !scene_cut && !fg_frame.has_value();

                    if (fg_out->generated && fg_frame) {
                        swapchain_->NoteWaited(fg_frame->acquired, fg_out->timeline, fg_out->timeline_value,
                                               fg_out->timeline_owner);
                        fg_frame->rendered = fg_out->fg_ready;
                        (void)swapchain_->Present(*fg_frame);

                        const std::uint64_t step_ns = std::clamp<std::uint64_t>(
                            static_cast<std::uint64_t>(fg_ema_interval_ns_ * (0.96 / static_cast<double>(mult))),
                            2'000'000ULL, 15'000'000ULL);
                        const std::uint64_t elapsed_ns = graphics::SteadyNowNs() - now_ns;
                        if (mult == 2) {
                            const std::uint64_t target_ns = std::clamp<std::uint64_t>(
                                static_cast<std::uint64_t>(fg_ema_interval_ns_ * 0.45), 3'000'000ULL, 10'000'000ULL);
                            const std::uint64_t first_wait_ns =
                                target_ns > elapsed_ns ? target_ns - elapsed_ns : 0ULL;
                            if (!wait_pacing_ns(first_wait_ns)) return {};
                        } else {
                            const std::uint64_t first_wait_ns = step_ns > elapsed_ns ? step_ns - elapsed_ns : 0ULL;
                            if (!wait_ns_unlocked(first_wait_ns)) return {};
                        }

                        for (int k = 2; k < mult; ++k) {
                            if (Presenter::Get().HasPending()) break;
                            Result<std::optional<graphics::VulkanSwapchain::Frame>> extra_k =
                                swapchain_->TryAcquireSameGeneration();
                            if (extra_k && *extra_k) {
                                const float alpha_k = static_cast<float>(k) / static_cast<float>(mult);
                                Result<upscale::FrameGenOutput> ex_k =
                                    framegen_->SynthesizeExtra(**extra_k, alpha_k, /*extrapolate=*/false,
                                                               {0.0F, 0.0F});
                                if (ex_k && ex_k->generated) {
                                    swapchain_->NoteWaited((*extra_k)->acquired, ex_k->timeline, ex_k->timeline_value,
                                                           ex_k->timeline_owner);
                                    (*extra_k)->rendered = ex_k->fg_ready;
                                    (void)swapchain_->Present(**extra_k);
                                    ++gen_this_frame;
                                    ++fg_gen_count_;
                                }
                            }
                            if (!wait_ns_unlocked(step_ns)) return {};
                        }
                    }
                    record_fg_stats(gen_this_frame > 0, acq_miss);
                }
            }
        }
    }
    return swapchain_->Present(frame);
}

void Layer::DrawOverlay(graphics::VulkanSwapchain::Frame& frame, const graphics::OverlayFrame& overlay) {
    if (overlay_ == nullptr) {
        Result<std::unique_ptr<graphics::OverlayCompositor>> made =
            graphics::OverlayCompositor::Create(device_->vulkan());
        if (!made) {
            std::fprintf(stderr, "[nightcap] overlay off: %s\n", made.error().message.c_str());
            overlay_failed_ = true;
            return;
        }
        overlay_ = std::move(*made);
    }
    if (Result<VkSemaphore> drawn = overlay_->Draw(frame, overlay)) {
        frame.rendered = *drawn;
    } else {
        std::fprintf(stderr, "[nightcap] overlay off: %s\n", drawn.error().message.c_str());
        overlay_.reset();
        overlay_failed_ = true;
    }
}

void RestartFrameReport() {
    FrameWindow& w = Window();
    const std::lock_guard guard(w.lock);
    w.Clear(w.previous_ns);
    (void)EncodeTotalsNow().Take();
    (void)TakeEncodeThreadCost();
    graphics::DriverWaits& waits = graphics::DriverWaitTotals();
    for (std::atomic<std::uint64_t>* ns : {&waits.acquire_ns, &waits.submit_ns, &waits.present_ns}) {
        ns->store(0, std::memory_order_relaxed);
    }
}

}  // namespace nightcap::metal
