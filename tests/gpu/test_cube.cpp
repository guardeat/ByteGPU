// Cube textures (GPU tests): orientation of every face, rendering into faces, mips, depth comparison. The fixture fails
// on any validation warning or error.

#include "cube_shadow.frag.hpp"
#include "cube_view.frag.hpp"
#include "direction.frag.hpp"
#include "fullscreen_uv.vert.hpp"
#include "support/error_text.hpp"
#include "support/gpu_fixture.hpp"
#include "support/image.hpp"

#include <bytee/gpu/cube.hpp>
#include <bytee/gpu/graph/render_graph.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace gpu = bytee::gpu;
using bytee::tests::DeviceFixture;
using bytee::tests::Rgba8;
using bytee::tests::Rgba8Image;
using gpu::CubeFace;
using gpu::CubeFaceAxes;
using gpu::ResourceState;
using gpu::TextureUsage;
using Vector = std::array<float, 3>;

namespace {

constexpr gpu::Format k_format = gpu::Format::RGBA8Unorm;

// Matches tests/shaders/view_ray.glsl.
struct ViewPushConstants {
    CubeFaceAxes view;
    uint32_t texture_index = 0;
    uint32_t sampler_index = 0;
    float lod = 0.0f;
    float reference = 0.0f;
};
static_assert(sizeof(ViewPushConstants) == 52);

constexpr Vector cross(const Vector& a, const Vector& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vector normalize(const Vector& v) {
    const float length = std::hypot(v[0], v[1], v[2]);
    return {v[0] / length, v[1] / length, v[2] / length};
}

gpu::GraphicsPipeline make_pipeline(gpu::Device& device, std::span<const uint32_t> fragment) {
    static constexpr std::array k_formats{k_format};
    return device
        .create_graphics_pipeline({.vertex = {.spirv = shaders::fullscreen_uv_vert},
                                   .fragment = {.spirv = fragment},
                                   .color_formats = k_formats,
                                   .debug_name = "cube test"})
        .value();
}

gpu::Sampler make_sampler(gpu::Device& device, gpu::Filter filter, std::optional<gpu::CompareOp> compare = {}) {
    return device
        .create_sampler({.mag_filter = filter,
                         .min_filter = filter,
                         .mipmap_mode = gpu::MipmapMode::Nearest,
                         .compare = compare,
                         .debug_name = "cube test"})
        .value();
}

// Draws a square view into a fresh target and returns the image.
Rgba8Image render_view(gpu::Device& device, gpu::GraphicsPipelineHandle pipeline, uint32_t size,
                       const ViewPushConstants& constants) {
    const gpu::Texture target = device
                                    .create_texture({.extent = {.width = size, .height = size},
                                                     .format = k_format,
                                                     .usage = TextureUsage::ColorAttachment | TextureUsage::CopySrc})
                                    .value();
    auto commands = device.begin_commands();
    REQUIRE(commands.has_value());
    const gpu::TextureBarrier to_attachment{
        .texture = target, .before = ResourceState::Undefined, .after = ResourceState::ColorAttachment};
    commands->barrier({}, std::span{&to_attachment, 1});
    const gpu::ColorAttachment color{.texture = target};
    commands->begin_render_pass({.colors = std::span{&color, 1}});
    commands->bind_pipeline(pipeline);
    commands->push_constants(constants);
    commands->draw(3);
    commands->end_render_pass();
    const auto done = device.submit(std::move(*commands));
    REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));
    return bytee::tests::read_rgba8(device, target, ResourceState::ColorAttachment);
}

// Different in every texel and on every face.
Rgba8Image face_image(uint32_t size, uint32_t layer) {
    Rgba8Image image{.width = size, .height = size};
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            image.pixels.push_back({static_cast<uint8_t>(40 * (layer + 1)), static_cast<uint8_t>(50 * x),
                                    static_cast<uint8_t>(50 * y), 255});
        }
    }
    return image;
}

} // namespace

TEST_CASE_FIXTURE(DeviceFixture, "A camera inside a cube sees each uploaded face upright and not mirrored") {
    constexpr uint32_t k_size = 4;
    const gpu::Texture cube = device
                                  .create_texture({.dimension = gpu::TextureDimension::TextureCube,
                                                   .extent = {.width = k_size, .height = k_size},
                                                   .array_layers = gpu::k_cube_face_count,
                                                   .format = k_format,
                                                   .usage = TextureUsage::Sampled | TextureUsage::CopyDst,
                                                   .debug_name = "cube"})
                                  .value();
    for (uint32_t layer = 0; layer < gpu::k_cube_face_count; ++layer) {
        const Rgba8Image image = face_image(k_size, layer);
        REQUIRE(device.upload(cube, std::as_bytes(std::span{image.pixels}), {.region = {.base_array_layer = layer}})
                    .has_value());
    }
    const gpu::GraphicsPipeline pipeline = make_pipeline(device, shaders::cube_view_frag);
    const gpu::Sampler sampler = make_sampler(device, gpu::Filter::Nearest);
    for (const CubeFace face : gpu::k_cube_faces) {
        const uint32_t layer = gpu::cube_face_layer(face);
        // The face's own camera: one pixel per texel, so the view is the uploaded image.
        const Rgba8Image view = render_view(device, pipeline, k_size,
                                            {.view = gpu::cube_face_axes(face),
                                             .texture_index = gpu::bindless_index(cube),
                                             .sampler_index = gpu::bindless_index(sampler)});
        bytee::tests::check_image(view, face_image(k_size, layer), 0, std::format("cube_face_{}", layer));
    }
}

// Every face is rendered by its camera with the world direction as color, through the graph (a transient cube, one pass
// per face). Whatever direction is sampled must then return itself, across edges and corners too.
TEST_CASE_FIXTURE(DeviceFixture, "Faces rendered by their cameras fit together: sampling a direction returns it") {
    struct FacePass {
        const gpu::GraphicsPipeline* pipeline = nullptr;
        gpu::graph::TextureRef* cube = nullptr;
        CubeFace face = CubeFace::Right;
        void setup(gpu::graph::PassBuilder& builder) {
            if (face == CubeFace::Right) {
                *cube = builder.create_texture("directions", {.dimension = gpu::TextureDimension::TextureCube,
                                                              .extent = {.width = 128, .height = 128},
                                                              .array_layers = gpu::k_cube_face_count,
                                                              .format = k_format});
            }
            builder.color_attachment({.texture = *cube, .array_layer = gpu::cube_face_layer(face)});
        }
        void execute(gpu::graph::PassContext& context) {
            context.commands().bind_pipeline(*pipeline);
            context.commands().push_constants(ViewPushConstants{.view = gpu::cube_face_axes(face)});
            context.commands().draw(3);
        }
    };
    struct ViewPass {
        const gpu::GraphicsPipeline* pipeline = nullptr;
        const gpu::Sampler* sampler = nullptr;
        gpu::graph::TextureRef cube;
        gpu::graph::TextureRef target;
        CubeFaceAxes view;
        void setup(gpu::graph::PassBuilder& builder) {
            builder.read(cube);
            builder.color_attachment({.texture = target});
        }
        void execute(gpu::graph::PassContext& context) {
            context.commands().bind_pipeline(*pipeline);
            context.commands().push_constants(
                ViewPushConstants{.view = view,
                                  .texture_index = gpu::bindless_index(context.texture(cube)),
                                  .sampler_index = gpu::bindless_index(*sampler)});
            context.commands().draw(3);
        }
    };
    constexpr uint32_t k_size = 64;
    const gpu::GraphicsPipeline direction_pipeline = make_pipeline(device, shaders::direction_frag);
    const gpu::GraphicsPipeline view_pipeline = make_pipeline(device, shaders::cube_view_frag);
    const gpu::Sampler sampler = make_sampler(device, gpu::Filter::Linear);
    const gpu::Texture target = device
                                    .create_texture({.extent = {.width = k_size, .height = k_size},
                                                     .format = k_format,
                                                     .usage = TextureUsage::ColorAttachment | TextureUsage::CopySrc})
                                    .value();
    gpu::graph::RenderGraph graph{device};
    for (const Vector& toward : {Vector{1.0f, 0.2f, 0.9f},
                                 {-1.0f, 1.0f, 1.0f},
                                 {0.3f, -1.0f, -0.4f},
                                 {-0.7f, -0.6f, -0.5f},
                                 {0.1f, 1.0f, 0.2f}}) {
        const Vector forward = normalize(toward);
        const Vector right = normalize(cross(forward, {0, 1, 0}));
        graph.reset();
        gpu::graph::TextureRef cube;
        std::array<FacePass, gpu::k_cube_face_count> faces{};
        for (const CubeFace face : gpu::k_cube_faces) {
            FacePass& pass = faces[gpu::cube_face_layer(face)];
            pass = {.pipeline = &direction_pipeline, .cube = &cube, .face = face};
            graph.add_pass("Face", pass);
        }
        ViewPass view{.pipeline = &view_pipeline,
                      .sampler = &sampler,
                      .cube = cube,
                      .target = graph.import_texture(
                          "target", target, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc}),
                      .view = {.forward = forward, .right = right, .up = cross(right, forward)}};
        graph.add_pass("View", view);
        const auto done = graph.execute();
        REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));

        // The reference draws the same view directly. Interpolating between texels costs a little precision.
        const Rgba8Image expected = render_view(device, direction_pipeline, k_size, {.view = view.view});
        bytee::tests::check_image(bytee::tests::read_rgba8(device, target, ResourceState::CopySrc), expected, 3,
                                  "cube_directions");
    }
}

TEST_CASE_FIXTURE(DeviceFixture, "Cube mips are generated face by face") {
    constexpr uint32_t k_size = 8;
    const gpu::Texture cube = device
                                  .create_texture({.dimension = gpu::TextureDimension::TextureCube,
                                                   .extent = {.width = k_size, .height = k_size},
                                                   .mip_levels = 4,
                                                   .array_layers = gpu::k_cube_face_count,
                                                   .format = k_format,
                                                   .usage = TextureUsage::Sampled | TextureUsage::CopyDst})
                                  .value();
    const auto color = [](uint32_t layer) { return Rgba8{static_cast<uint8_t>(40 * layer), 90, 7, 255}; };
    for (uint32_t layer = 0; layer < gpu::k_cube_face_count; ++layer) {
        const Rgba8Image image = bytee::tests::solid_image(k_size, k_size, color(layer));
        REQUIRE(device
                    .upload(cube, std::as_bytes(std::span{image.pixels}),
                            {.region = {.base_array_layer = layer}, .after = ResourceState::CopyDst})
                    .has_value());
    }
    auto commands = device.begin_commands();
    REQUIRE(commands.has_value());
    commands->generate_mips(cube);
    const gpu::TextureBarrier to_read{
        .texture = cube, .before = ResourceState::CopyDst, .after = ResourceState::ShaderRead};
    commands->barrier({}, std::span{&to_read, 1});
    REQUIRE(device.submit(std::move(*commands)).has_value());

    const gpu::GraphicsPipeline pipeline = make_pipeline(device, shaders::cube_view_frag);
    const gpu::Sampler sampler = make_sampler(device, gpu::Filter::Nearest);
    for (const CubeFace face : gpu::k_cube_faces) {
        const Rgba8Image view = render_view(device, pipeline, 4,
                                            {.view = gpu::cube_face_axes(face),
                                             .texture_index = gpu::bindless_index(cube),
                                             .sampler_index = gpu::bindless_index(sampler),
                                             .lod = 3.0f});
        bytee::tests::check_image(view, bytee::tests::solid_image(4, 4, color(gpu::cube_face_layer(face))), 1,
                                  "cube_mips");
    }
}

TEST_CASE_FIXTURE(DeviceFixture, "Depth cubes compare against the face the direction hits (point light shadows)") {
    const gpu::Texture cube =
        device
            .create_texture({.dimension = gpu::TextureDimension::TextureCube,
                             .extent = {.width = 8, .height = 8},
                             .array_layers = gpu::k_cube_face_count,
                             .format = gpu::Format::D32Float,
                             .usage = TextureUsage::DepthStencilAttachment | TextureUsage::Sampled,
                             .debug_name = "point light"})
            .value();
    const auto stored = [](uint32_t layer) { return 0.1f + 0.15f * static_cast<float>(layer); };
    auto commands = device.begin_commands();
    REQUIRE(commands.has_value());
    const gpu::TextureBarrier to_depth{
        .texture = cube, .before = ResourceState::Undefined, .after = ResourceState::DepthWrite};
    commands->barrier({}, std::span{&to_depth, 1});
    for (uint32_t layer = 0; layer < gpu::k_cube_face_count; ++layer) {
        commands->begin_render_pass(
            {.depth = gpu::DepthAttachment{.texture = cube, .array_layer = layer, .clear_depth = stored(layer)}});
        commands->end_render_pass();
    }
    const gpu::TextureBarrier to_read{
        .texture = cube, .before = ResourceState::DepthWrite, .after = ResourceState::ShaderRead};
    commands->barrier({}, std::span{&to_read, 1});
    REQUIRE(device.submit(std::move(*commands)).has_value());

    const gpu::GraphicsPipeline pipeline = make_pipeline(device, shaders::cube_shadow_frag);
    const gpu::Sampler sampler = make_sampler(device, gpu::Filter::Nearest, gpu::CompareOp::GreaterOrEqual);
    for (const CubeFace face : gpu::k_cube_faces) {
        for (const float difference : {-0.05f, 0.05f}) { // behind and in front of the stored depth
            const Rgba8Image view = render_view(device, pipeline, 4,
                                                {.view = gpu::cube_face_axes(face),
                                                 .texture_index = gpu::bindless_index(cube),
                                                 .sampler_index = gpu::bindless_index(sampler),
                                                 .reference = stored(gpu::cube_face_layer(face)) + difference});
            const Rgba8 expected = difference > 0.0f ? Rgba8{255, 255, 255, 255} : Rgba8{0, 0, 0, 255};
            bytee::tests::check_image(view, bytee::tests::solid_image(4, 4, expected), 0, "cube_shadow");
        }
    }
}
