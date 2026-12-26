#include "cascades.hpp"

#include <algorithm>
#include <cmath>

namespace bytee::samples {

namespace {

constexpr float k_blend_fraction = 0.1f; // of a slice's depth
constexpr float k_border_texels = 4.0f;  // around the sphere: snapping, the filter's width and the normal offset

struct Sphere {
    Vec3 center;
    float radius = 0.0f;
};

// The smallest sphere around the part of the view between two distances: centered on the view axis, touching the near
// and far corners (or only the far ones, for wide and short slices).
Sphere slice_bounds(const Camera& camera, float near, float far) noexcept {
    const float half_height = std::tan(camera.vertical_fov * 0.5f);
    const float corner = half_height * half_height * (1.0f + camera.aspect * camera.aspect); // squared, at distance 1
    const float center = std::min(0.5f * (near + far) * (1.0f + corner), far);
    const float radius = std::sqrt((far - center) * (far - center) + far * far * corner);
    return {.center = camera.position + camera.forward * center, .radius = radius};
}

// Practical split scheme: a mix of logarithmic and equal slices.
float slice_end(const Camera& camera, const CascadeSettings& settings, uint32_t index) noexcept {
    const float part = static_cast<float>(index + 1) / static_cast<float>(k_cascade_count);
    const float logarithmic = camera.near * std::pow(settings.distance / camera.near, part);
    const float equal = camera.near + (settings.distance - camera.near) * part;
    return settings.split * logarithmic + (1.0f - settings.split) * equal;
}

float snap(float value, float step) noexcept {
    return std::round(value / step) * step;
}

} // namespace

std::array<Cascade, k_cascade_count> fit_cascades(const Camera& camera, Vec3 to_sun,
                                                  const CascadeSettings& settings) noexcept {
    // The light's axes depend on the sun alone; the shadow map must not turn with the camera.
    const Vec3 hint = std::abs(to_sun.y) > 0.99f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    const Vec3 right = normalize(cross(hint, to_sun));
    const Vec3 up = cross(to_sun, right);

    std::array<Cascade, k_cascade_count> cascades;
    float begin = camera.near;
    for (uint32_t i = 0; i < k_cascade_count; ++i) {
        const float end = slice_end(camera, settings, i);
        const Sphere bounds = slice_bounds(camera, begin, end);
        const auto resolution = static_cast<float>(settings.resolution);
        const float half_size = bounds.radius * resolution / (resolution - 2.0f * k_border_texels);
        const float texel = 2.0f * half_size / resolution;
        const float x = snap(dot(right, bounds.center), texel);
        const float y = snap(dot(up, bounds.center), texel);
        const float z = dot(to_sun, bounds.center);

        // Orthographic: x and y in [-1, 1] over the map, depth 0 to 1 through the sphere towards the sun. Casters even
        // nearer to the sun are kept by the pipeline's depth clamp.
        const Vec3 row_x = right * (1.0f / half_size);
        const Vec3 row_y = up * (1.0f / half_size);
        const Vec3 row_z = to_sun * (0.5f / half_size);
        cascades[i] = {
            .world_to_shadow = {{row_x.x, row_y.x, row_z.x, 0.0f, //
                                 row_x.y, row_y.y, row_z.y, 0.0f, //
                                 row_x.z, row_y.z, row_z.z, 0.0f, //
                                 -x / half_size, -y / half_size, 0.5f - z * 0.5f / half_size, 1.0f}},
            .blend_start = end - (end - begin) * k_blend_fraction,
            .end = end,
            .texel_size = texel,
        };
        begin = cascades[i].blend_start; // the next cascade also covers the fade
    }
    return cascades;
}

} // namespace bytee::samples
