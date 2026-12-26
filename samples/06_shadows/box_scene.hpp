#pragma once

// The sample's world: a ground slab and a grid of boxes and towers, all axis-aligned.

#include "sample_math.hpp"

#include <cstdint>
#include <vector>

namespace bytee::samples {

// Matches Box in shaders/shadows.glsl.
struct Box {
    Vec3 center;
    Vec3 half_size;
    Vec3 color; // linear RGB
};

[[nodiscard]] inline std::vector<Box> make_box_scene() {
    std::vector<Box> boxes;
    const auto add = [&boxes](float x, float z, float width, float height, float depth, Vec3 color) {
        boxes.push_back({.center = {x, height * 0.5f, z},
                         .half_size = {width * 0.5f, height * 0.5f, depth * 0.5f},
                         .color = color});
    };
    boxes.push_back(
        {.center = {0.0f, -0.5f, 0.0f}, .half_size = {200.0f, 0.5f, 200.0f}, .color = {0.42f, 0.44f, 0.4f}});
    for (int32_t row = -9; row <= 2; ++row) {
        for (int32_t column = -8; column <= 8; ++column) {
            if (column == 0) {
                continue; // a street along the starting view
            }
            const auto variant = static_cast<uint32_t>(column * 7 + row * 13 + 1000);
            const float height = 0.6f + static_cast<float>(variant % 5) * 1.1f + (variant % 11 == 0 ? 9.0f : 0.0f);
            const float width = 1.0f + static_cast<float>(variant % 3) * 0.7f;
            const Vec3 color = variant % 2 == 0 ? Vec3{0.62f, 0.33f, 0.2f} : Vec3{0.55f, 0.52f, 0.45f};
            add(static_cast<float>(column) * 5.0f, static_cast<float>(row) * 6.0f, width, height, 1.6f, color);
        }
    }
    // Close to the starting point: a thin post, and a tower whose top is far outside the first cascades.
    add(1.2f, 4.0f, 0.12f, 2.2f, 0.12f, {0.2f, 0.25f, 0.6f});
    add(2.6f, 7.0f, 0.8f, 16.0f, 0.8f, {0.5f, 0.5f, 0.55f});
    return boxes;
}

} // namespace bytee::samples
