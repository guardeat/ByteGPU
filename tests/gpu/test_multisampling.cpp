// Multisampled render targets (GPU tests): drawn with several samples per pixel, averaged by a shader, checked on the
// image.

#include "average_samples.frag.hpp"
#include "color.frag.hpp"
#include "fullscreen.vert.hpp"
#include "fullscreen_uv.vert.hpp"
#include "support/error_text.hpp"
#include "support/gpu_fixture.hpp"
#include "support/image.hpp"
#include "triangle.vert.hpp"

#include <bytee/gpu/graph/render_graph.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <span>

namespace core = bytee::core;
namespace gpu = bytee::gpu;
using bytee::tests::DeviceFixture;
using bytee::tests::Rgba8;
using bytee::tests::Rgba8Image;
using gpu::ResourceState;
using gpu::TextureUsage;

namespace {

constexpr core::Extent3D k_extent{.width = 64, .height = 64};
constexpr std::array k_color_formats{gpu::Format::RGBA8Unorm};
constexpr gpu::Format k_depth_format = gpu::Format::D32Float;

struct ColorConstants { // color.frag, triangle.vert, fullscreen.vert
    std::array<float, 4> color{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 2> offset{};
    float depth = 0.5f;
    std::uint32_t reverse_winding = 0;
};

struct DrawPass {
    std::uint32_t sample_count = 1;
    std::function<void(gpu::CommandList&)> draw;
    gpu::graph::TextureRef color;

    void setup(gpu::graph::PassBuilder& builder) {
        color = builder.create_texture(
            "color", {.extent = k_extent, .sample_count = sample_count, .format = k_color_formats[0]});
        const gpu::graph::TextureRef depth = builder.create_texture(
            "depth", {.extent = k_extent, .sample_count = sample_count, .format = k_depth_format});
        builder.color_attachment({.texture = color});
        builder.depth_attachment({.texture = depth, .store = gpu::StoreOp::DontCare});
    }
    void execute(gpu::graph::PassContext& context) { draw(context.commands()); }
};

struct AveragePass {
    gpu::GraphicsPipelineHandle pipeline;
    gpu::graph::TextureRef source;
    gpu::graph::TextureRef target;
    std::uint32_t sample_count = 1;

    void setup(gpu::graph::PassBuilder& builder) {
        builder.read(source);
        builder.color_attachment({.texture = target});
    }
    void execute(gpu::graph::PassContext& context) {
        context.commands().bind_pipeline(pipeline);
        context.commands().push_constants(std::array{gpu::bindless_index(context.texture(source)), sample_count});
        context.commands().draw(3);
    }
};

struct MultisamplingFixture : DeviceFixture {
    gpu::GraphicsPipeline average = create({.vertex = {.spirv = shaders::fullscreen_uv_vert},
                                            .fragment = {.spirv = shaders::average_samples_frag},
                                            .color_formats = k_color_formats,
                                            .debug_name = "average samples"});

    gpu::GraphicsPipeline create(const gpu::GraphicsPipelineDesc& desc) {
        auto created = device.create_graphics_pipeline(desc);
        REQUIRE_MESSAGE(created.has_value(), bytee::tests::error_text(created));
        return std::move(created).value();
    }
    gpu::GraphicsPipeline create_color(std::span<const std::uint32_t> vertex, std::uint32_t sample_count,
                                       bool alpha_to_coverage = false) {
        return create({.vertex = {.spirv = vertex},
                       .fragment = {.spirv = shaders::color_frag},
                       .color_formats = k_color_formats,
                       .depth_format = k_depth_format,
                       .depth = {.test = true, .write = true},
                       .sample_count = sample_count,
                       .alpha_to_coverage = alpha_to_coverage,
                       .debug_name = "multisampled"});
    }

    // Averages what `draw` renders with `sample_count` samples.
    Rgba8Image render(std::uint32_t sample_count, std::function<void(gpu::CommandList&)> draw) {
        const gpu::Texture target =
            device
                .create_texture({.extent = k_extent,
                                 .format = k_color_formats[0],
                                 .usage = TextureUsage::ColorAttachment | TextureUsage::CopySrc})
                .value();
        gpu::graph::RenderGraph graph{device};
        DrawPass draw_pass{.sample_count = sample_count, .draw = std::move(draw)};
        graph.add_pass("draw", draw_pass);
        AveragePass average_pass{
            .pipeline = average,
            .source = draw_pass.color,
            .target = graph.import_texture(
                "target", target, {.before = ResourceState::Undefined, .after = ResourceState::ColorAttachment}),
            .sample_count = sample_count};
        graph.add_pass("average", average_pass);
        const auto done = graph.execute();
        REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));
        return bytee::tests::read_rgba8(device, target, ResourceState::ColorAttachment);
    }
};

std::ptrdiff_t count_partly_covered(const Rgba8Image& image) {
    return std::ranges::count_if(image.pixels, [](Rgba8 pixel) { return pixel.r > 0 && pixel.r < 255; });
}

} // namespace

TEST_CASE_FIXTURE(MultisamplingFixture, "Several samples per pixel make soft edges") {
    const gpu::GraphicsPipeline pipeline = create_color(shaders::triangle_vert, 4);
    const Rgba8Image image = render(4, [&](gpu::CommandList& commands) {
        commands.bind_pipeline(pipeline);
        commands.push_constants(ColorConstants{});
        commands.draw(3);
    });
    CHECK(image.at(32, 40) == Rgba8{255, 255, 255, 255});
    CHECK(image.at(2, 2).r == 0);
    CHECK(count_partly_covered(image) > 30); // two slanted edges, 32 rows
    for (const Rgba8 pixel : image.pixels) {
        const int quarters = (pixel.r + 32) / 64;
        REQUIRE(std::abs(pixel.r - quarters * 255 / 4) <= 1);
    }
}

TEST_CASE_FIXTURE(MultisamplingFixture, "The depth test works per sample") {
    const gpu::GraphicsPipeline triangle = create_color(shaders::triangle_vert, 4);
    const gpu::GraphicsPipeline fullscreen = create_color(shaders::fullscreen_vert, 4);
    const Rgba8Image image = render(4, [&](gpu::CommandList& commands) {
        commands.bind_pipeline(triangle); // near, black: it leaves samples of its edge pixels to what is behind
        commands.push_constants(ColorConstants{.color = {0.0f, 0.0f, 0.0f, 1.0f}, .depth = 0.75f});
        commands.draw(3);
        commands.bind_pipeline(fullscreen);
        commands.push_constants(ColorConstants{.depth = 0.25f});
        commands.draw(3);
    });
    CHECK(image.at(32, 40).r == 0);
    CHECK(image.at(2, 2).r == 255);
    CHECK(count_partly_covered(image) > 30);
}

TEST_CASE_FIXTURE(MultisamplingFixture, "Alpha to coverage writes a share of the samples") {
    const gpu::GraphicsPipeline pipeline = create_color(shaders::fullscreen_vert, 4, true);
    const auto shade_of = [&](float alpha) {
        const Rgba8Image image = render(4, [&](gpu::CommandList& commands) {
            commands.bind_pipeline(pipeline);
            commands.push_constants(ColorConstants{.color = {1.0f, 1.0f, 1.0f, alpha}});
            commands.draw(3);
        });
        int sum = 0; // a GPU may vary the samples from pixel to pixel
        for (const Rgba8 pixel : image.pixels) {
            sum += pixel.r;
        }
        return sum / static_cast<int>(image.pixels.size());
    };
    CHECK(shade_of(0.0f) == 0);
    CHECK(shade_of(1.0f) == 255);
    const int half = shade_of(0.5f);
    CHECK(half >= 60);
    CHECK(half <= 195);
}

TEST_CASE_FIXTURE(MultisamplingFixture, "Invalid multisampled descriptions are rejected") {
    const auto code_of = [this](const gpu::TextureDesc& desc) {
        const auto created = device.create_texture(desc);
        REQUIRE_FALSE(created.has_value());
        return created.error().code();
    };
    const gpu::TextureDesc valid{.extent = k_extent,
                                 .sample_count = 4,
                                 .format = gpu::Format::RGBA8Unorm,
                                 .usage = TextureUsage::ColorAttachment | TextureUsage::Sampled};
    CHECK(device.create_texture(valid).value().is_valid());
    gpu::TextureDesc desc = valid;
    SUBCASE("sample count") {
        desc.sample_count = 3;
    }
    SUBCASE("no samples") {
        desc.sample_count = 0;
    }
    SUBCASE("mip levels") {
        desc.mip_levels = 2;
    }
    SUBCASE("layers") {
        desc.array_layers = 2;
    }
    SUBCASE("only sampled") {
        desc.usage = TextureUsage::Sampled;
    }
    SUBCASE("copied") {
        desc.usage |= TextureUsage::CopySrc;
    }
    CHECK(code_of(desc) == core::ErrorCode::InvalidArgument);

    const auto pipeline = device.create_graphics_pipeline({.vertex = {.spirv = shaders::triangle_vert},
                                                           .fragment = {.spirv = shaders::color_frag},
                                                           .color_formats = k_color_formats,
                                                           .alpha_to_coverage = true});
    REQUIRE_FALSE(pipeline.has_value()); // with one sample
    CHECK(pipeline.error().code() == core::ErrorCode::InvalidArgument);
}

TEST_CASE_FIXTURE(MultisamplingFixture, "The graph rejects attachments of different sample counts") {
    struct MixedPass {
        gpu::graph::TextureRef color;
        void setup(gpu::graph::PassBuilder& builder) {
            builder.color_attachment({.texture = color});
            builder.depth_attachment(
                {.texture = builder.create_texture("depth", {.extent = k_extent, .format = k_depth_format})});
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    const gpu::Texture color = device
                                   .create_texture({.extent = k_extent,
                                                    .sample_count = 4,
                                                    .format = k_color_formats[0],
                                                    .usage = TextureUsage::ColorAttachment})
                                   .value();
    gpu::graph::RenderGraph graph{device};
    MixedPass mixed{.color = graph.import_texture(
                        "color", color, {.before = ResourceState::Undefined, .after = ResourceState::ColorAttachment})};
    graph.add_pass("mixed", mixed);
    const auto compiled = graph.compile();
    REQUIRE_FALSE(compiled.has_value());
    CHECK(compiled.error().message() ==
          "render graph: pass 'mixed' has attachments of different sample counts ('color' 4, 'depth' 1)");
}
