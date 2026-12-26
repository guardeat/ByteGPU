// The cascade fit of samples/06_shadows (CPU only): coverage, overlap and stability.

#include "cascades.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace samples = bytee::samples;
using samples::Camera;
using samples::Cascade;
using samples::CascadeSettings;
using samples::Vec3;

namespace {

Vec3 transform(const samples::Mat4& matrix, Vec3 p) {
    const auto row = [&](std::size_t r) {
        return matrix.m[r] * p.x + matrix.m[4 + r] * p.y + matrix.m[8 + r] * p.z + matrix.m[12 + r];
    };
    return {row(0), row(1), row(2)};
}

std::vector<Camera> cameras() {
    std::vector<Camera> result;
    for (const Vec3 forward : {Vec3{0, 0, -1}, Vec3{1, 0, 0}, Vec3{0.5f, -0.7f, 0.3f}, Vec3{-0.2f, 0.9f, 0.4f}}) {
        for (const float aspect : {0.5f, 1.0f, 2.4f}) {
            result.push_back({.position = {12.3f, 1.7f, -45.6f},
                              .forward = samples::normalize(forward),
                              .vertical_fov = 1.15f,
                              .aspect = aspect});
        }
    }
    return result;
}

const std::array k_suns{samples::normalize(Vec3{0.4f, 1.0f, 0.3f}), samples::normalize(Vec3{-1.0f, 0.1f, 0.2f}),
                        Vec3{0.0f, 1.0f, 0.0f}};

// The corners of the camera's view at `distance`.
std::array<Vec3, 4> view_corners(const Camera& camera, float distance) {
    const Vec3 right = samples::normalize(samples::cross(camera.forward, {0, 1, 0}));
    const Vec3 up = samples::cross(right, camera.forward);
    const float half_height = std::tan(camera.vertical_fov * 0.5f) * distance;
    std::array<Vec3, 4> corners;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const float x = (i & 1u) != 0 ? 1.0f : -1.0f;
        const float y = (i & 2u) != 0 ? 1.0f : -1.0f;
        corners[i] = camera.position + camera.forward * distance + right * (x * half_height * camera.aspect) +
                     up * (y * half_height);
    }
    return corners;
}

} // namespace

TEST_CASE("Every cascade covers its slice, with room for the filter") {
    const CascadeSettings settings;
    const float limit = 1.0f - 2.0f * 3.0f / static_cast<float>(settings.resolution); // three texels from the edge
    for (const Camera& camera : cameras()) {
        for (const Vec3 sun : k_suns) {
            const auto cascades = samples::fit_cascades(camera, sun, settings);
            float begin = camera.near;
            for (const Cascade& cascade : cascades) {
                for (const float distance : {begin, cascade.end}) {
                    for (const Vec3 corner : view_corners(camera, distance)) {
                        const Vec3 p = transform(cascade.world_to_shadow, corner);
                        CHECK(std::abs(p.x) <= limit);
                        CHECK(std::abs(p.y) <= limit);
                        CHECK(p.z >= 0.0f);
                        CHECK(p.z <= 1.0f);
                    }
                }
                begin = cascade.blend_start; // the next cascade must cover the fade too
            }
        }
    }
}

TEST_CASE("Cascades follow each other up to the shadow distance, coarser with distance") {
    for (const float split : {0.0f, 0.5f, 1.0f}) {
        const auto cascades = samples::fit_cascades({}, k_suns[0], {.distance = 120.0f, .split = split});
        CHECK(cascades.back().end == doctest::Approx(120.0f));
        for (std::size_t i = 0; i < cascades.size(); ++i) {
            CHECK(cascades[i].blend_start < cascades[i].end);
            if (i > 0) {
                CHECK(cascades[i].blend_start > cascades[i - 1].end);
                CHECK(cascades[i].texel_size > cascades[i - 1].texel_size);
            }
        }
    }
}

TEST_CASE("Depth grows towards the sun") {
    const auto cascades = samples::fit_cascades({}, k_suns[0], {});
    for (const Cascade& cascade : cascades) {
        const Vec3 p{1.0f, 2.0f, -3.0f};
        CHECK(transform(cascade.world_to_shadow, p + k_suns[0]).z > transform(cascade.world_to_shadow, p).z);
    }
}

TEST_CASE("Shadow maps move in whole texels while the camera moves and turns") {
    const CascadeSettings settings;
    const Vec3 fixed{3.0f, 0.5f, -7.0f}; // a point in the world
    for (const Vec3 sun : k_suns) {
        const auto reference = samples::fit_cascades({}, sun, settings);
        for (int step = 1; step <= 50; ++step) {
            const float t = static_cast<float>(step);
            const auto moved = samples::fit_cascades(
                {.position = {0.037f * t, 0.011f * t, -0.053f * t},
                 .forward = samples::normalize(Vec3{std::sin(0.02f * t), 0.1f, -std::cos(0.02f * t)})},
                sun, settings);
            for (std::size_t i = 0; i < moved.size(); ++i) {
                CHECK(moved[i].texel_size == reference[i].texel_size);
                const Vec3 before = transform(reference[i].world_to_shadow, fixed);
                const Vec3 after = transform(moved[i].world_to_shadow, fixed);
                const float half = static_cast<float>(settings.resolution) * 0.5f;
                for (const float texels : {(after.x - before.x) * half, (after.y - before.y) * half}) {
                    CHECK(std::abs(texels - std::round(texels)) < 0.02f); // float rounding
                }
            }
        }
    }
}
