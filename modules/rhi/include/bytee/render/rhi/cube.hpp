#pragma once

// Faces of cube textures (TextureDimension::TextureCube) and how they are oriented.

#include <array>
#include <cstdint>

namespace bytee::render::rhi {

inline constexpr uint32_t k_cube_face_count = 6;

// Directions in ByteRender's right-handed, Y-up world. The values are the array layers.
enum class CubeFace : uint32_t {
    Right,    // +X
    Left,     // -X
    Up,       // +Y
    Down,     // -Y
    Forward,  // -Z
    Backward, // +Z
};

inline constexpr std::array k_cube_faces{CubeFace::Right, CubeFace::Left,    CubeFace::Up,
                                         CubeFace::Down,  CubeFace::Forward, CubeFace::Backward};

[[nodiscard]] constexpr uint32_t cube_face_layer(CubeFace face) noexcept {
    return static_cast<uint32_t>(face);
}

// The camera whose image a face holds: unit vectors as x, y, z. Use a square view of 90 degrees to render a face.
struct CubeFaceAxes {
    std::array<float, 3> forward{};
    std::array<float, 3> right{}; // forward x up
    std::array<float, 3> up{};
};

[[nodiscard]] constexpr CubeFaceAxes cube_face_axes(CubeFace face) noexcept {
    switch (face) {
    case CubeFace::Right: return {.forward = {1, 0, 0}, .right = {0, 0, 1}, .up = {0, 1, 0}};
    case CubeFace::Left: return {.forward = {-1, 0, 0}, .right = {0, 0, -1}, .up = {0, 1, 0}};
    case CubeFace::Up: return {.forward = {0, 1, 0}, .right = {1, 0, 0}, .up = {0, 0, 1}};
    case CubeFace::Down: return {.forward = {0, -1, 0}, .right = {1, 0, 0}, .up = {0, 0, -1}};
    case CubeFace::Forward: return {.forward = {0, 0, -1}, .right = {1, 0, 0}, .up = {0, 1, 0}};
    case CubeFace::Backward: return {.forward = {0, 0, 1}, .right = {-1, 0, 0}, .up = {0, 1, 0}};
    }
    return {};
}

} // namespace bytee::render::rhi
