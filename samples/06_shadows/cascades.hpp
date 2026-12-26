#pragma once

// Cascaded shadow maps, the CPU side: splits the camera's view into slices and fits one light projection to each.

#include "sample_math.hpp"

#include <array>
#include <cstdint>

namespace bytee::samples {

inline constexpr uint32_t k_cascade_count = 4;

struct Camera {
    Vec3 position;
    Vec3 forward{0.0f, 0.0f, -1.0f}; // normalized
    float vertical_fov = 1.0f;       // radians
    float aspect = 1.0f;
    float near = 0.1f;
};

struct CascadeSettings {
    float distance = 80.0f;     // shadows end here (meters along the view direction)
    float split = 0.8f;         // 0: equal slices, 1: logarithmic (more detail near the camera)
    uint32_t resolution = 2048; // texels per side of one cascade
};

// One slice of the view. Neighbouring slices overlap between `blend_start` and `end`, where the shader fades from one
// cascade to the next. Matches Cascade in shaders/shadows.glsl.
struct Cascade {
    Mat4 world_to_shadow; // clip space of the shadow map (reverse-Z: 1 towards the light)
    float blend_start = 0.0f;
    float end = 0.0f;
    float texel_size = 0.0f; // meters
};

// `to_sun` is normalized. Each projection covers the bounding sphere of its slice, so its size does not depend on where
// the camera looks, and moves in whole texels: shadow edges stay still while the camera moves.
[[nodiscard]] std::array<Cascade, k_cascade_count> fit_cascades(const Camera& camera, Vec3 to_sun,
                                                                const CascadeSettings& settings) noexcept;

} // namespace bytee::samples
