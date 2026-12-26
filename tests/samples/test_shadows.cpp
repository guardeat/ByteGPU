// samples/06_shadows rendered without a window and compared with a reference: rays traced on the CPU decide which
// pixels the sun reaches.

#include "shadow_renderer.hpp"
#include "support/error_text.hpp"
#include "support/gpu_fixture.hpp"
#include "support/image.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace render = bytee::render;
namespace rhi = bytee::render::rhi;
namespace samples = bytee::samples;
using bytee::tests::DeviceFixture;
using bytee::tests::Rgba8;
using bytee::tests::Rgba8Image;
using samples::Box;
using samples::Cascade;
using samples::Vec3;

namespace {

constexpr uint32_t k_width = 480;
constexpr uint32_t k_height = 270;
constexpr uint32_t k_step = 3; // every third pixel in x and y is checked: tracing them all takes a minute in Debug

struct Hit {
    float distance = 0.0f;
    Vec3 normal;
};

// The entry point of a ray into a box (or the start, with no normal, for rays that begin inside).
std::optional<Hit> intersect(const Box& box, Vec3 origin, Vec3 direction) {
    float enter = 0.0f;
    float leave = std::numeric_limits<float>::max();
    Vec3 normal;
    const auto clip = [&](float o, float d, float center, float half, Vec3 axis) {
        if (d == 0.0f) {
            return std::abs(o - center) <= half;
        }
        const float side = d > 0.0f ? 1.0f : -1.0f;
        const float near = (center - side * half - o) / d;
        if (near > enter) {
            enter = near;
            normal = axis * -side;
        }
        leave = std::min(leave, (center + side * half - o) / d);
        return enter <= leave;
    };
    if (!clip(origin.x, direction.x, box.center.x, box.half_size.x, {1, 0, 0}) ||
        !clip(origin.y, direction.y, box.center.y, box.half_size.y, {0, 1, 0}) ||
        !clip(origin.z, direction.z, box.center.z, box.half_size.z, {0, 0, 1})) {
        return std::nullopt;
    }
    return Hit{.distance = enter, .normal = normal};
}

std::optional<Hit> trace(std::span<const Box> boxes, Vec3 origin, Vec3 direction) {
    std::optional<Hit> nearest;
    for (const Box& box : boxes) {
        const std::optional<Hit> hit = intersect(box, origin, direction);
        if (hit && (!nearest || hit->distance < nearest->distance)) {
            nearest = hit;
        }
    }
    return nearest;
}

bool is_blocked(std::span<const Box> boxes, Vec3 origin, Vec3 direction) {
    return std::ranges::any_of(boxes, [&](const Box& box) { return intersect(box, origin, direction).has_value(); });
}

enum class Expected : uint8_t {
    Lit,
    Shadowed,
    Unclear, // next to a shadow's edge, no surface, or beyond the last cascade
};

// What a pixel must show. Points within `margin` meters of a shadow edge (seen from the sun) are unclear: the map's
// texels and the filter decide there.
Expected expected_at(std::span<const Box> boxes, const samples::ShadowFrame& frame, std::span<const Cascade> cascades,
                     uint32_t x, uint32_t y) {
    const samples::Camera& camera = frame.camera;
    const Vec3 right = samples::normalize(samples::cross(camera.forward, {0, 1, 0}));
    const Vec3 up = samples::cross(right, camera.forward);
    const float half_height = std::tan(camera.vertical_fov * 0.5f);
    const float ndc_x = (static_cast<float>(x) + 0.5f) / static_cast<float>(k_width) * 2.0f - 1.0f;
    const float ndc_y = 1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(k_height) * 2.0f;
    const Vec3 ray = camera.forward + right * (ndc_x * half_height * camera.aspect) + up * (ndc_y * half_height);
    const std::optional<Hit> hit = trace(boxes, camera.position, ray);
    if (!hit || hit->distance >= cascades.back().blend_start) { // the ray advances 1 m of view distance per unit
        return Expected::Unclear;
    }
    const float n_dot_l = samples::dot(hit->normal, frame.to_sun);
    if (n_dot_l <= 0.0f) {
        return Expected::Shadowed;
    }
    const auto cascade =
        std::ranges::find_if(cascades, [&](const Cascade& c) { return hit->distance < c.blend_start; });
    const float margin = 4.5f * cascade->texel_size;
    const Vec3 surface = camera.position + ray * hit->distance + hit->normal * 1e-3f;
    const Vec3 side = samples::normalize(samples::cross(frame.to_sun, {0.3f, 0.2f, 0.9f}));
    const Vec3 other_side = samples::cross(frame.to_sun, side);
    std::optional<bool> shadowed;
    for (const float radius : {0.0f, 0.33f * margin, 0.67f * margin, margin}) {
        for (int i = 0; i < 8; ++i) {
            const float angle = static_cast<float>(i) * 0.7853982f;
            const Vec3 offset = side * (radius * std::cos(angle)) + other_side * (radius * std::sin(angle));
            // Slide along the sun's direction back onto the surface's plane.
            const Vec3 start = surface + offset - frame.to_sun * (samples::dot(offset, hit->normal) / n_dot_l);
            const bool blocked = is_blocked(boxes, start, frame.to_sun);
            if (shadowed && *shadowed != blocked) {
                return Expected::Unclear;
            }
            shadowed = blocked;
        }
    }
    return *shadowed ? Expected::Shadowed : Expected::Lit;
}

} // namespace

TEST_CASE_FIXTURE(DeviceFixture, "Cascaded shadow maps agree with ray-traced shadows") {
    const std::vector<Box> boxes = samples::make_box_scene();
    auto renderer = samples::create_shadow_renderer(device, rhi::Format::RGBA8Unorm, 1, boxes);
    REQUIRE_MESSAGE(renderer.has_value(), bytee::tests::error_text(renderer));
    rhi::Texture target = device
                              .create_texture({.extent = {.width = k_width, .height = k_height},
                                               .format = rhi::Format::RGBA8Unorm,
                                               .usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::CopySrc,
                                               .debug_name = "sun visibility"})
                              .value();
    render::RenderGraph graph{device};

    struct View {
        Vec3 position;
        Vec3 forward;
        Vec3 to_sun;
    };
    const std::vector<View> views{
        {.position = {0.0f, 1.7f, 10.0f}, .forward = {0.0f, -0.1f, -1.0f}, .to_sun = {0.55f, 0.7f, 0.4f}},
        {.position = {0.0f, 6.0f, 14.0f}, .forward = {-0.3f, -0.35f, -1.0f}, .to_sun = {-0.5f, 0.45f, -0.3f}},
        {.position = {-20.0f, 25.0f, 10.0f}, .forward = {0.6f, -0.9f, -0.8f}, .to_sun = {0.3f, 1.0f, 0.2f}},
    };
    for (std::size_t view = 0; view < views.size(); ++view) {
        const samples::ShadowFrame frame{
            .camera = {.position = views[view].position,
                       .forward = samples::normalize(views[view].forward),
                       .aspect = static_cast<float>(k_width) / static_cast<float>(k_height)},
            .to_sun = samples::normalize(views[view].to_sun),
            .view = samples::ShadowView::SunVisibility,
        };
        graph.reset();
        const render::TextureRef ref = graph.import_texture(
            "target", target, {.before = rhi::ResourceState::Undefined, .after = rhi::ResourceState::CopySrc});
        const auto added = renderer->add_passes(graph, ref, frame);
        REQUIRE_MESSAGE(added.has_value(), bytee::tests::error_text(added));
        const auto done = graph.execute();
        REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));
        const Rgba8Image image = bytee::tests::read_rgba8(device, target, rhi::ResourceState::CopySrc);

        const auto cascades = samples::fit_cascades(frame.camera, frame.to_sun, frame.cascades);
        std::size_t lit = 0;
        std::size_t shadowed = 0;
        std::size_t wrong = 0;
        Rgba8Image marked = image; // wrong pixels in red, for inspection
        for (uint32_t y = 0; y < k_height; y += k_step) {
            for (uint32_t x = 0; x < k_width; x += k_step) {
                const Expected expected = expected_at(boxes, frame, cascades, x, y);
                const uint8_t actual = image.at(x, y).r;
                lit += expected == Expected::Lit ? 1 : 0;
                shadowed += expected == Expected::Shadowed ? 1 : 0;
                if ((expected == Expected::Lit && actual < 250) || (expected == Expected::Shadowed && actual > 5)) {
                    ++wrong;
                    marked.pixels[std::size_t{y} * k_width + x] = Rgba8{255, 0, 0, 255};
                }
            }
        }
        CAPTURE(view);
        CAPTURE(lit);
        CAPTURE(shadowed);
        const std::size_t checked = image.pixels.size() / (k_step * k_step);
        CHECK(lit > checked / 10); // the comparison is about something
        CHECK(shadowed > checked / 10);
        CHECK(wrong <= 2); // pixel centers exactly on an edge
        if (wrong > 2) {
            bytee::tests::write_ppm(marked, std::format("shadows_{}_wrong.ppm", view));
        }
    }
}
