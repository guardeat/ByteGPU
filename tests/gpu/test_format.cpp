#include <bytee/gpu/cube.hpp>
#include <bytee/gpu/format.hpp>
#include <bytee/gpu/texture.hpp>

#include <doctest/doctest.h>

#include <array>

using namespace bytee::gpu;

static_assert(bytes_per_texel(Format::RGBA8Unorm) == 4);
static_assert(bytes_per_texel(Format::RGBA16Float) == 8);
static_assert(bytes_per_texel(Format::RGBA32Float) == 16);
static_assert(bytes_per_texel(Format::Undefined) == 0);
static_assert(is_depth_format(Format::D32Float) && !has_stencil(Format::D32Float));
static_assert(is_depth_format(Format::D32FloatS8Uint) && has_stencil(Format::D32FloatS8Uint));
static_assert(!is_depth_format(Format::RGBA8Srgb) && is_srgb_format(Format::RGBA8Srgb));

static_assert(image_size(Format::RGBA8Unorm, {.width = 3, .height = 5}) == 60);
static_assert(image_size(Format::BC1Srgb, {.width = 8, .height = 4}) == 16);
static_assert(image_size(Format::BC7Srgb, {.width = 9, .height = 1}) == 48); // three blocks
static_assert(is_block_compressed(Format::BC5Unorm) && !is_block_compressed(Format::RG8Unorm));
static_assert(is_srgb_format(Format::BC7Srgb) && !is_srgb_format(Format::BC7Unorm));

TEST_CASE("Full mip chains include the 1x1 level") {
    CHECK(full_mip_count({.width = 1, .height = 1}) == 1);
    CHECK(full_mip_count({.width = 256, .height = 256}) == 9);
    CHECK(full_mip_count({.width = 300, .height = 20}) == 9);           // driven by the largest dimension
    CHECK(full_mip_count({.width = 4, .height = 4, .depth = 64}) == 7); // 3D: depth counts too
}

TEST_CASE("Mip extents halve down to 1") {
    using bytee::core::Extent3D;
    CHECK(mip_extent({.width = 300, .height = 20, .depth = 4}, 0) == Extent3D{.width = 300, .height = 20, .depth = 4});
    CHECK(mip_extent({.width = 300, .height = 20, .depth = 4}, 3) == Extent3D{.width = 37, .height = 2, .depth = 1});
    CHECK(mip_extent({.width = 300, .height = 20, .depth = 4}, 8) == Extent3D{.width = 1, .height = 1, .depth = 1});
    CHECK(mip_extent({.width = 300, .height = 20, .depth = 4}, 40) == Extent3D{.width = 1, .height = 1, .depth = 1});
}

// Faces are ordinary right-handed cameras; the GPU tests build on this.
TEST_CASE("Cube face cameras look along their names and are right-handed") {
    using Vector = std::array<float, 3>;
    const std::array<Vector, 6> forward{{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, -1}, {0, 0, 1}}};
    for (const CubeFace face : k_cube_faces) {
        const CubeFaceAxes axes = cube_face_axes(face);
        CHECK(axes.forward == forward[cube_face_layer(face)]);
        const Vector& f = axes.forward;
        const Vector& u = axes.up;
        const Vector forward_cross_up{f[1] * u[2] - f[2] * u[1], f[2] * u[0] - f[0] * u[2], f[0] * u[1] - f[1] * u[0]};
        CHECK(axes.right == forward_cross_up);
    }
}

TEST_CASE("Format names") {
    CHECK(to_string(Format::BGRA8Srgb) == "BGRA8Srgb");
    CHECK(to_string(Format::D32FloatS8Uint) == "D32FloatS8Uint");
}
