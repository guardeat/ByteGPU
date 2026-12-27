// CommandList::generate_mips() (GPU tests): every level is read back and compared with averages computed on the CPU.
// The fixture fails on any validation warning or error.

#include "support/error_text.hpp"
#include "support/gpu_fixture.hpp"
#include "support/image.hpp"

#include <bytee/render/graph/render_graph.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <vector>

namespace core = bytee::core;
namespace render = bytee::render;
namespace rhi = bytee::render::rhi;
using bytee::tests::DeviceFixture;
using bytee::tests::Rgba8;
using bytee::tests::Rgba8Image;
using rhi::ResourceState;
using rhi::TextureUsage;

namespace {

// Uploads one RGBA8 image per layer into mip 0, generates the rest and leaves everything in CopySrc.
rhi::Texture make_mipped(rhi::Device& device, rhi::Format format, std::span<const Rgba8Image> layers) {
    const core::Extent3D extent{.width = layers[0].width, .height = layers[0].height};
    rhi::Texture texture = device
                               .create_texture({.extent = extent,
                                                .mip_levels = rhi::full_mip_count(extent),
                                                .array_layers = static_cast<uint32_t>(layers.size()),
                                                .format = format,
                                                .usage = TextureUsage::CopyDst | TextureUsage::CopySrc,
                                                .debug_name = "mipped"})
                               .value();
    for (uint32_t layer = 0; layer < layers.size(); ++layer) {
        const auto uploaded = device.upload(texture, std::as_bytes(std::span{layers[layer].pixels}),
                                            {.region = {.base_array_layer = layer}, .after = ResourceState::CopyDst});
        REQUIRE_MESSAGE(uploaded.has_value(), bytee::tests::error_text(uploaded));
    }
    auto commands = device.begin_commands();
    REQUIRE(commands.has_value());
    commands->generate_mips(texture); // levels 1 and up are still Undefined
    const rhi::TextureBarrier to_read{
        .texture = texture, .before = ResourceState::CopyDst, .after = ResourceState::CopySrc};
    commands->barrier({}, std::span{&to_read, 1});
    const auto done = device.submit(std::move(*commands));
    REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));
    return texture;
}

// Averages 2x2 blocks (even sizes, or 1).
Rgba8Image halve(const Rgba8Image& image) {
    Rgba8Image half{.width = std::max(image.width / 2, 1u), .height = std::max(image.height / 2, 1u)};
    for (uint32_t y = 0; y < half.height; ++y) {
        for (uint32_t x = 0; x < half.width; ++x) {
            const auto average = [&](uint8_t Rgba8::* channel) {
                uint32_t sum = 0;
                for (uint32_t i = 0; i < 4; ++i) {
                    sum += image.at(std::min(x * 2 + (i & 1u), image.width - 1),
                                    std::min(y * 2 + (i >> 1u), image.height - 1)).*
                           channel;
                }
                return static_cast<uint8_t>((sum + 2) / 4);
            };
            half.pixels.push_back({average(&Rgba8::r), average(&Rgba8::g), average(&Rgba8::b), average(&Rgba8::a)});
        }
    }
    return half;
}

// Different in every texel and layer.
Rgba8Image pattern(uint32_t width, uint32_t height, uint32_t layer) {
    Rgba8Image image{.width = width, .height = height};
    for (uint32_t i = 0; i < width * height; ++i) {
        image.pixels.push_back({static_cast<uint8_t>(i * 37 + layer * 50), static_cast<uint8_t>(i * 11),
                                static_cast<uint8_t>(255 - i * 5), static_cast<uint8_t>(layer * 80)});
    }
    return image;
}

} // namespace

TEST_CASE_FIXTURE(DeviceFixture, "Generated mips average the level above, in every layer") {
    for (const core::Extent2D size : {core::Extent2D{.width = 16, .height = 16}, {.width = 32, .height = 4}}) {
        std::vector<Rgba8Image> layers;
        for (uint32_t layer = 0; layer < 3; ++layer) {
            layers.push_back(pattern(size.width, size.height, layer));
        }
        const rhi::Texture texture = make_mipped(device, rhi::Format::RGBA8Unorm, layers);
        const uint32_t mips = device.info(texture).mip_levels;
        for (uint32_t layer = 0; layer < layers.size(); ++layer) {
            Rgba8Image expected = layers[layer];
            for (uint32_t mip = 0; mip < mips; ++mip) {
                const Rgba8Image actual = bytee::tests::read_rgba8(device, texture, ResourceState::CopySrc, mip, layer);
                // Rounding differs between GPUs and adds up over the levels; level 0 must be untouched.
                bytee::tests::check_image(actual, expected, mip == 0 ? 0 : 2,
                                          std::format("mips_{}x{}_mip{}_layer{}", size.width, size.height, mip, layer));
                expected = halve(expected);
            }
        }
    }
}

TEST_CASE_FIXTURE(DeviceFixture, "Generated mips: sRGB is averaged in linear light") {
    Rgba8Image checker{.width = 8, .height = 8};
    for (uint32_t i = 0; i < 64; ++i) {
        checker.pixels.push_back((i % 8 + i / 8) % 2 == 0 ? Rgba8{0, 0, 0, 255} : Rgba8{255, 255, 255, 255});
    }
    const rhi::Texture texture = make_mipped(device, rhi::Format::RGBA8Srgb, std::span{&checker, 1});
    for (uint32_t mip = 1; mip < 4; ++mip) {
        const uint32_t size = 8u >> mip;
        // Half of the light is 188 in sRGB; averaging the encoded values would give 128.
        bytee::tests::check_image(bytee::tests::read_rgba8(device, texture, ResourceState::CopySrc, mip),
                                  bytee::tests::solid_image(size, size, Rgba8{188, 188, 188, 255}), 2,
                                  std::format("mips_srgb_{}", mip));
    }
}

TEST_CASE_FIXTURE(DeviceFixture, "Generated mips: odd sizes reach 1x1 without foreign texels") {
    const Rgba8 color{200, 100, 50, 255};
    const Rgba8Image image = bytee::tests::solid_image(13, 5, color);
    const rhi::Texture texture = make_mipped(device, rhi::Format::RGBA8Unorm, std::span{&image, 1});
    CHECK(device.info(texture).mip_levels == 4);
    for (uint32_t mip = 0; mip < 4; ++mip) {
        const core::Extent3D size = rhi::mip_extent({.width = 13, .height = 5}, mip);
        bytee::tests::check_image(bytee::tests::read_rgba8(device, texture, ResourceState::CopySrc, mip),
                                  bytee::tests::solid_image(size.width, size.height, color), 1,
                                  std::format("mips_odd_{}", mip));
    }
}

TEST_CASE_FIXTURE(DeviceFixture, "Which textures can generate mips") {
    const auto can = [&](rhi::Format format, core::Flags<TextureUsage> usage) {
        const rhi::Texture texture =
            device
                .create_texture(
                    {.extent = {.width = 4, .height = 4}, .mip_levels = 3, .format = format, .usage = usage})
                .value();
        return device.info(texture).can_generate_mips;
    };
    CHECK(can(rhi::Format::RGBA8Unorm, TextureUsage::CopyDst));
    CHECK(can(rhi::Format::RGBA8Srgb, TextureUsage::CopyDst | TextureUsage::Sampled));
    CHECK(can(rhi::Format::RGBA16Float, TextureUsage::CopyDst));
    CHECK_FALSE(can(rhi::Format::RGBA8Unorm, TextureUsage::Sampled)); // cannot be written
    CHECK_FALSE(can(rhi::Format::R32Uint, TextureUsage::CopyDst));    // integers are not filtered
    CHECK_FALSE(can(rhi::Format::D32Float, TextureUsage::CopyDst));
    const rhi::Texture volume = device
                                    .create_texture({.dimension = rhi::TextureDimension::Texture3D,
                                                     .extent = {.width = 4, .height = 4, .depth = 4},
                                                     .mip_levels = 3,
                                                     .format = rhi::Format::RGBA8Unorm,
                                                     .usage = TextureUsage::CopyDst})
                                    .value();
    CHECK_FALSE(device.info(volume).can_generate_mips); // MoltenVK does not filter over depth
}

// The fixture reports the validation error if the image lacks what the blits need.
TEST_CASE_FIXTURE(DeviceFixture, "Generating mips needs no usage beyond CopyDst") {
    const rhi::Texture texture = device
                                     .create_texture({.extent = {.width = 8, .height = 8},
                                                      .mip_levels = 4,
                                                      .format = rhi::Format::RGBA8Unorm,
                                                      .usage = TextureUsage::CopyDst | TextureUsage::Sampled})
                                     .value();
    const Rgba8Image image = pattern(8, 8, 0);
    REQUIRE(
        device.upload(texture, std::as_bytes(std::span{image.pixels}), {.after = ResourceState::CopyDst}).has_value());
    auto commands = device.begin_commands();
    REQUIRE(commands.has_value());
    commands->generate_mips(texture);
    REQUIRE(device.submit(std::move(*commands)).has_value());
    REQUIRE(device.wait_idle().has_value());
}

TEST_CASE_FIXTURE(DeviceFixture, "In the render graph: render level 0, generate the rest, read the last one") {
    struct RenderPass {
        render::TextureRef texture;
        void setup(render::PassBuilder& builder) {
            texture = builder.create_texture(
                "scene", {.extent = {.width = 8, .height = 8}, .mip_levels = 4, .format = rhi::Format::RGBA8Unorm});
            builder.color_attachment({.texture = texture, .clear = {1.0f, 0.0f, 1.0f, 1.0f}});
        }
        void execute(render::PassContext& /*context*/) {}
    };
    struct MipPass {
        render::TextureRef texture;
        void setup(render::PassBuilder& builder) { builder.write(texture, ResourceState::CopyDst); }
        void execute(render::PassContext& context) { context.commands().generate_mips(context.texture(texture)); }
    };
    struct CopyPass {
        render::TextureRef texture;
        render::BufferRef result;
        void setup(render::PassBuilder& builder) {
            builder.read(texture, ResourceState::CopySrc);
            builder.write(result, ResourceState::CopyDst);
        }
        void execute(render::PassContext& context) {
            context.commands().copy_texture_to_buffer(context.texture(texture), {.mip_level = 3},
                                                      context.buffer(result), 0);
        }
    };
    const rhi::Buffer result =
        device
            .create_buffer(
                {.size = sizeof(Rgba8), .usage = rhi::BufferUsage::CopyDst, .memory = rhi::MemoryLocation::Readback})
            .value();
    render::RenderGraph graph{device};
    RenderPass scene;
    graph.add_pass("Scene", scene);
    MipPass mips{.texture = scene.texture};
    graph.add_pass("Mips", mips);
    CopyPass copy{.texture = scene.texture,
                  .result = graph.import_buffer(
                      "result", result, {.before = ResourceState::Undefined, .after = ResourceState::HostRead})};
    graph.add_pass("Copy", copy);
    const auto done = graph.execute();
    REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));
    CHECK_FALSE(graph.pass(0).culled); // level 0 feeds the others
    REQUIRE(device.wait_idle().has_value());
    Rgba8 pixel;
    REQUIRE(device.read(result, 0, std::as_writable_bytes(std::span{&pixel, 1})).has_value());
    CHECK(pixel == Rgba8{255, 0, 255, 255});
}
