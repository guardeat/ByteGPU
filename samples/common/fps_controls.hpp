#pragma once

// Drives an FpsCamera: WASD walks, the mouse looks, Space jumps, Shift sprints. Esc releases the mouse, a click outside
// the UI captures it again. Needs a current ImGui context.

#include "fps_camera.hpp"
#include "sample_window.hpp"

#include <imgui.h>
#include <numbers>
#include <optional>

namespace bytee::samples {

class FpsControls {
private:
    std::optional<CursorPosition> last_cursor_;

public:
    static constexpr float k_mouse_sensitivity = 0.0025f; // radians per point
    static constexpr float k_walk_speed = 5.0f;           // meters per second
    static constexpr float k_sprint_factor = 2.2f;

    void update(const SampleWindow& window, FpsCamera& camera, float seconds) {
        update_cursor_capture(window);
        if (window.is_cursor_captured()) {
            const CursorPosition cursor = window.cursor_position();
            if (last_cursor_) {
                camera.look(static_cast<float>(cursor.x - last_cursor_->x) * k_mouse_sensitivity,
                            -static_cast<float>(cursor.y - last_cursor_->y) * k_mouse_sensitivity);
            }
            last_cursor_ = cursor;
        } else {
            last_cursor_.reset(); // no jump when the cursor is captured again
        }

        const float speed = k_walk_speed * (window.is_key_down(Key::LeftShift) ? k_sprint_factor : 1.0f) * seconds;
        const float forward = (window.is_key_down(Key::W) ? 1.0f : 0.0f) - (window.is_key_down(Key::S) ? 1.0f : 0.0f);
        const float right = (window.is_key_down(Key::D) ? 1.0f : 0.0f) - (window.is_key_down(Key::A) ? 1.0f : 0.0f);
        const float diagonal = (forward != 0.0f && right != 0.0f) ? std::numbers::sqrt2_v<float> * 0.5f : 1.0f;
        camera.walk(forward * speed * diagonal, right * speed * diagonal);
        if (window.is_key_down(Key::Space)) {
            camera.jump();
        }
        camera.update(seconds);
    }

private:
    static void update_cursor_capture(const SampleWindow& window) {
        if (window.is_cursor_captured() && window.is_key_down(Key::Escape)) {
            window.set_cursor_captured(false);
        } else if (!window.is_cursor_captured() && window.is_mouse_button_down(MouseButton::Left) &&
                   !ImGui::GetIO().WantCaptureMouse) {
            window.set_cursor_captured(true);
        }
    }
};

} // namespace bytee::samples
