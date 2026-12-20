// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include <SDL3/SDL.h>

#include <optional>

#include "nightcap/base/fg_mouse.h"
#include "nightcap/platform/sdl_events.h"

namespace nightcap::platform {
namespace {

using Payload = std::optional<PlatformEventPayload>;

Payload Resized(SDL_Window* window, WindowChange change) {
    WindowResizedEvent size{.change = change};
    if (!SDL_GetWindowSize(window, &size.logical_width, &size.logical_height)) return std::nullopt;
    if (!SDL_GetWindowSizeInPixels(window, &size.pixel_width, &size.pixel_height)) return std::nullopt;
    if (const float scale = SDL_GetWindowDisplayScale(window); scale > 0.0f) size.display_scale = scale;
    return size;
}

Payload FromWindow(SDL_Window* window, const SDL_Event& event) {
    if (window == nullptr) return std::nullopt;
    switch (event.type) {
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED: return QuitEvent{};
    case SDL_EVENT_WINDOW_MOVED: return WindowMovedEvent{.x = event.window.data1, .y = event.window.data2};
    case SDL_EVENT_WINDOW_MINIMIZED: return WindowMinimizedEvent{.minimized = true};
    case SDL_EVENT_WINDOW_RESTORED: return WindowMinimizedEvent{.minimized = false};
    case SDL_EVENT_WINDOW_FOCUS_GAINED: return WindowFocusEvent{.focused = true};
    case SDL_EVENT_WINDOW_FOCUS_LOST: return WindowFocusEvent{.focused = false};
    case SDL_EVENT_WINDOW_MOUSE_ENTER: return PointerCrossingEvent{.entered = true};
    case SDL_EVENT_WINDOW_MOUSE_LEAVE: return PointerCrossingEvent{.entered = false};
    case SDL_EVENT_WINDOW_RESIZED: return Resized(window, WindowChange::kResized);
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: return Resized(window, WindowChange::kPixelSizeChanged);
    case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED: return Resized(window, WindowChange::kDisplayScaleChanged);
    case SDL_EVENT_WINDOW_ENTER_FULLSCREEN: return Resized(window, WindowChange::kEnterFullscreen);
    case SDL_EVENT_WINDOW_LEAVE_FULLSCREEN: return Resized(window, WindowChange::kLeaveFullscreen);
    default: return std::nullopt;
    }
}

Payload FromKeyboard(const SDL_Event& event) {
    switch (event.type) {
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP: {
        const SDL_KeyboardEvent& key = event.key;
        return KeyEvent{
            .pressed = key.down,
            .repeat = key.repeat,
            .scancode = static_cast<std::uint32_t>(key.scancode),
            .keycode = static_cast<std::uint32_t>(key.key),
            .modifiers = static_cast<std::uint32_t>(key.mod)};
    }
    case SDL_EVENT_TEXT_INPUT: return TextInputEvent{.text = event.text.text != nullptr ? event.text.text : ""};
    case SDL_EVENT_TEXT_EDITING: {
        const SDL_TextEditingEvent& edit = event.edit;
        return TextEditingEvent{
            .text = edit.text != nullptr ? edit.text : "", .start = edit.start, .length = edit.length};
    }
    default: return std::nullopt;
    }
}

Payload FromMouse(const SDL_Event& event, bool relative) {
    switch (event.type) {
    case SDL_EVENT_MOUSE_MOTION: {
        const SDL_MouseMotionEvent& motion = event.motion;
        const bool camera_drag = relative || ((motion.state & SDL_BUTTON_RMASK) != 0);
        nightcap::fg_mouse::AddDelta(motion.xrel, motion.yrel, camera_drag);
        return MouseMotionEvent{
            .x = motion.x,
            .y = motion.y,
            .delta_x = motion.xrel,
            .delta_y = motion.yrel,
            .buttons = motion.state,
            .relative = relative};
    }
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP: {
        const SDL_MouseButtonEvent& button = event.button;
        return MouseButtonEvent{
            .pressed = button.down,
            .button = button.button,
            .clicks = button.clicks,
            .x = button.x,
            .y = button.y,
            .relative = relative};
    }
    case SDL_EVENT_MOUSE_WHEEL: {
        const SDL_MouseWheelEvent& wheel = event.wheel;
        return MouseWheelEvent{
            .delta_x = wheel.x,
            .delta_y = wheel.y,
            .mouse_x = wheel.mouse_x,
            .mouse_y = wheel.mouse_y,
            .relative = relative};
    }
    default: return std::nullopt;
    }
}

Payload FromDevices(const SDL_Event& event) {
    switch (event.type) {
    case SDL_EVENT_GAMEPAD_ADDED:
    case SDL_EVENT_GAMEPAD_REMAPPED:
        return GamepadConnectionEvent{
            .instance_id = event.gdevice.which,
            .connected = true,
            .remapped = event.type == SDL_EVENT_GAMEPAD_REMAPPED};
    case SDL_EVENT_GAMEPAD_REMOVED:
        return GamepadConnectionEvent{.instance_id = event.gdevice.which, .connected = false};
    case SDL_EVENT_GAMEPAD_AXIS_MOTION:
        return GamepadAxisEvent{.instance_id = event.gaxis.which, .axis = event.gaxis.axis, .value = event.gaxis.value};
    case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
    case SDL_EVENT_GAMEPAD_BUTTON_UP:
        return GamepadButtonEvent{
            .instance_id = event.gbutton.which, .button = event.gbutton.button, .pressed = event.gbutton.down};
    case SDL_EVENT_AUDIO_DEVICE_ADDED:
    case SDL_EVENT_AUDIO_DEVICE_REMOVED:
    case SDL_EVENT_AUDIO_DEVICE_FORMAT_CHANGED: return AudioDevicesChangedEvent{};
    default: return std::nullopt;
    }
}

Payload Convert(SDL_Window* window, const SDL_Event& event, bool relative) {
    if (event.type >= SDL_EVENT_WINDOW_FIRST && event.type <= SDL_EVENT_WINDOW_LAST) return FromWindow(window, event);
    if (Payload payload = FromKeyboard(event)) return payload;
    if (Payload payload = FromMouse(event, relative)) return payload;
    return FromDevices(event);
}

}

bool ConvertSdlEvent(SDL_Window* window, const SDL_Event& source, bool relative, PlatformEvent* destination) {
    if (destination == nullptr) return false;
    destination->timestamp_ns = source.common.timestamp;
    destination->window_id = window != nullptr ? SDL_GetWindowID(window) : 0;
    if (source.type == SDL_EVENT_QUIT) {
        destination->window_id = 0;
        destination->payload = QuitEvent{};
        return true;
    }
    Payload payload = Convert(window, source, relative);
    if (!payload) return false;
    destination->payload = std::move(*payload);
    return true;
}

}
