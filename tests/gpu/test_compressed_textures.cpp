// Block compressed textures (GPU tests): blocks written by hand must come out in the colors they stand for. The fixture
// fails on any validation warning or error.

#include "fullscreen_uv.vert.hpp"
#include "support/error_text.hpp"
#include "support/gpu_fixture.hpp"
#include "support/image.hpp"
#include "textured.frag.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

namespace core = bytee::core;
namespace gpu = bytee::gpu;
using bytee::tests::DeviceFixture;
using bytee::tests::Rgba8;
using bytee::tests::Rgba8Image;
using gpu::Format;
using gpu::ResourceState;
using gpu::TextureUsage;

namespace {

using Block = std::array<std::uint8_t, 16>;

// Each of one color: the first of its two end points, which index 0 selects everywhere.
constexpr std::array<std::uint8_t, 8> k_bc1_red{0x00, 0xF8};            // 5, 6 and 5 bits: 1111100000000000
constexpr Block k_bc3_half_green{128, 0, 0, 0, 0, 0, 0, 0, 0xE0, 0x07}; // alpha, then as BC1
constexpr Block k_bc5{255, 0, 0, 0, 0, 0, 0, 0, 64};                    // red, then green
// Mode 6: 7 bits of each end point's channels from bit 7 on (R0 R1 G0 G1 B0 B1 A0 A1), then a low bit for each point.
constexpr Block k_bc7_blue{0x40, 0, 0, 0, 0xF8, 0xFF, 0xFF, 0xFF, 0x01};

struct PushConstants {
    std::uint32_t texture_index = 0;
    std::uint32_t sampler_index = 0;
    float lod = 0.0f;
    std::uint32_t use_lod = 1;
};

struct CompressedFixture : DeviceFixture {
    [[nodiscard]] gpu::Texture make_texture(Format format, core::Extent3D extent, std::uint32_t mips) {
        auto texture =
            device.create_texture({.extent = extent,
                                   .mip_levels = mips,
                                   .format = format,
                                   .usage = TextureUsage::Sampled | TextureUsage::CopyDst | TextureUsage::CopySrc,
                                   .debug_name = "compressed"});
        REQUIRE_MESSAGE(texture.has_value(), bytee::tests::error_text(texture));
        return std::move(*texture);
    }

    // What a shader reads in the middle.
    [[nodiscard]] Rgba8 sample(const gpu::Texture& texture) {
        static constexpr std::array k_formats{Format::RGBA8Unorm};
        const gpu::GraphicsPipeline pipeline =
            device
                .create_graphics_pipeline({.vertex = {.spirv = shaders::fullscreen_uv_vert},
                                           .fragment = {.spirv = shaders::textured_frag},
                                           .color_formats = k_formats})
                .value();
        const gpu::Sampler sampler = device.create_sampler({}).value();
        const gpu::Texture target =
            device
                .create_texture({.extent = {.width = 4, .height = 4},
                                 .format = Format::RGBA8Unorm,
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
        commands->push_constants(PushConstants{.texture_index = gpu::bindless_index(texture),
                                               .sampler_index = gpu::bindless_index(sampler)});
        commands->draw(3);
        commands->end_render_pass();
        REQUIRE(device.submit(std::move(*commands)).has_value());
        std::array<Rgba8, 16> pixels{};
        const auto downloaded = device.download(target, std::as_writable_bytes(std::span{pixels}),
                                                {.before = ResourceState::ColorAttachment});
        REQUIRE_MESSAGE(downloaded.has_value(), bytee::tests::error_text(downloaded));
        REQUIRE(device.wait_idle().has_value());
        return pixels[5];
    }
};

} // namespace

TEST_CASE_FIXTURE(CompressedFixture, "Shaders read the colors of every block format") {
    struct Case {
        Format format = Format::Undefined;
        std::span<const std::uint8_t> block;
        Rgba8 color;
    };
    const std::array cases{
        Case{.format = Format::BC1Unorm, .block = k_bc1_red, .color = {255, 0, 0, 255}},
        Case{.format = Format::BC1Srgb, .block = k_bc1_red, .color = {255, 0, 0, 255}},
        Case{.format = Format::BC3Unorm, .block = k_bc3_half_green, .color = {0, 255, 0, 128}},
        Case{.format = Format::BC3Srgb, .block = k_bc3_half_green, .color = {0, 255, 0, 128}},
        Case{.format = Format::BC5Unorm, .block = k_bc5, .color = {255, 64, 0, 255}},
        Case{.format = Format::BC7Unorm, .block = k_bc7_blue, .color = {0, 0, 255, 255}},
        Case{.format = Format::BC7Srgb, .block = k_bc7_blue, .color = {0, 0, 255, 255}},
    };
    for (const Case& expected : cases) {
        CAPTURE(gpu::to_string(expected.format));
        const gpu::Texture texture = make_texture(expected.format, {.width = 4, .height = 4}, 1);
        CHECK_FALSE(device.info(texture).can_generate_mips);
        const auto uploaded =
            device.upload(texture, std::as_bytes(expected.block), {.after = ResourceState::ShaderRead});
        REQUIRE_MESSAGE(uploaded.has_value(), bytee::tests::error_text(uploaded));
        const Rgba8 color = sample(texture);
        CHECK(std::abs(color.r - expected.color.r) <= 1);
        CHECK(std::abs(color.g - expected.color.g) <= 1);
        CHECK(std::abs(color.b - expected.color.b) <= 1);
        CHECK(std::abs(color.a - expected.color.a) <= 1);
    }
}

TEST_CASE_FIXTURE(CompressedFixture, "Every mip level of any size goes up and comes back unchanged") {
    const core::Extent3D extent{.width = 20, .height = 6}; // 20 x 6, 10 x 3, 5 x 1, 2 x 1, 1 x 1
    const gpu::Texture texture = make_texture(Format::BC1Unorm, extent, gpu::full_mip_count(extent));
    for (std::uint32_t mip = 0; mip < gpu::full_mip_count(extent); ++mip) {
        CAPTURE(mip);
        std::vector<std::byte> blocks(gpu::image_size(Format::BC1Unorm, gpu::mip_extent(extent, mip)));
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            blocks[i] = static_cast<std::byte>(i * 7 + mip);
        }
        REQUIRE(device.upload(texture, blocks, {.region = {.mip_level = mip}, .after = ResourceState::CopySrc})
                    .has_value());
        std::vector<std::byte> back(blocks.size());
        REQUIRE(device.download(texture, back, {.region = {.mip_level = mip}}).has_value());
        CHECK(back == blocks);
    }
}

TEST_CASE_FIXTURE(CompressedFixture, "Uploads consist of whole blocks") {
    const gpu::Texture texture = make_texture(Format::BC7Unorm, {.width = 10, .height = 8}, 1);
    const std::array<std::byte, 96> blocks{};
    const auto upload = [&](core::Offset3D offset, core::Extent3D extent, std::size_t size) {
        return device
            .upload(texture, std::span{blocks}.first(size),
                    {.region = {.offset = offset, .extent = extent}, .after = ResourceState::ShaderRead})
            .has_value();
    };
    CHECK(upload({}, {.width = 10, .height = 8}, 96));
    CHECK(upload({.x = 4, .y = 4}, {.width = 4, .height = 4}, 16));
    CHECK(upload({.x = 8, .y = 0}, {.width = 2, .height = 8}, 32)); // as far as the edge
    CHECK_FALSE(upload({.x = 2, .y = 0}, {.width = 4, .height = 4}, 16));
    CHECK_FALSE(upload({}, {.width = 6, .height = 4}, 32));
    CHECK_FALSE(upload({}, {.width = 4, .height = 4}, 64)); // as large as without compression
}

TEST_CASE_FIXTURE(CompressedFixture, "Nothing can be drawn into compressed textures") {
    const auto texture = device.create_texture(
        {.extent = {.width = 8, .height = 8}, .format = Format::BC7Unorm, .usage = TextureUsage::ColorAttachment});
    REQUIRE_FALSE(texture.has_value());
    CHECK(texture.error().code() == core::ErrorCode::NotSupported);
}
