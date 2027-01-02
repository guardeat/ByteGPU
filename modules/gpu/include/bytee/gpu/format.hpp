#pragma once

#include <bytee/core/types.hpp>

#include <cstdint>
#include <string_view>

namespace bytee::gpu {

// Texel formats supported by the RHI. Deliberately small: formats every desktop GPU (incl. Apple Silicon) supports.
// D24 depth formats are omitted on purpose (not supported by Apple GPUs).
enum class Format : uint16_t {
    Undefined,
    // 8-bit
    R8Unorm,
    RG8Unorm,
    RGBA8Unorm,
    RGBA8Srgb,
    BGRA8Unorm,
    BGRA8Srgb,
    // 16-bit float
    R16Float,
    RG16Float,
    RGBA16Float,
    // 32-bit
    R32Float,
    RG32Float,
    RGBA32Float,
    R32Uint,
    // packed
    RGB10A2Unorm,
    RG11B10Float,
    // depth / stencil
    D16Unorm,
    D32Float,
    D32FloatS8Uint,
    // block compressed: only to be sampled, uploaded and downloaded. Blocks of 4 x 4 texels.
    BC1Unorm, // RGB, and alpha that is 0 or 1; 8 bytes per block
    BC1Srgb,
    BC3Unorm, // RGBA; 16 bytes, as the following
    BC3Srgb,
    BC5Unorm, // RG: normals
    BC7Unorm, // RGBA, the best quality
    BC7Srgb,
};

[[nodiscard]] constexpr std::string_view to_string(Format format) noexcept {
    switch (format) {
    case Format::Undefined: return "Undefined";
    case Format::R8Unorm: return "R8Unorm";
    case Format::RG8Unorm: return "RG8Unorm";
    case Format::RGBA8Unorm: return "RGBA8Unorm";
    case Format::RGBA8Srgb: return "RGBA8Srgb";
    case Format::BGRA8Unorm: return "BGRA8Unorm";
    case Format::BGRA8Srgb: return "BGRA8Srgb";
    case Format::R16Float: return "R16Float";
    case Format::RG16Float: return "RG16Float";
    case Format::RGBA16Float: return "RGBA16Float";
    case Format::R32Float: return "R32Float";
    case Format::RG32Float: return "RG32Float";
    case Format::RGBA32Float: return "RGBA32Float";
    case Format::R32Uint: return "R32Uint";
    case Format::RGB10A2Unorm: return "RGB10A2Unorm";
    case Format::RG11B10Float: return "RG11B10Float";
    case Format::D16Unorm: return "D16Unorm";
    case Format::D32Float: return "D32Float";
    case Format::D32FloatS8Uint: return "D32FloatS8Uint";
    case Format::BC1Unorm: return "BC1Unorm";
    case Format::BC1Srgb: return "BC1Srgb";
    case Format::BC3Unorm: return "BC3Unorm";
    case Format::BC3Srgb: return "BC3Srgb";
    case Format::BC5Unorm: return "BC5Unorm";
    case Format::BC7Unorm: return "BC7Unorm";
    case Format::BC7Srgb: return "BC7Srgb";
    }
    return "Unknown";
}

[[nodiscard]] constexpr bool is_block_compressed(Format format) noexcept {
    switch (format) {
    case Format::BC1Unorm:
    case Format::BC1Srgb:
    case Format::BC3Unorm:
    case Format::BC3Srgb:
    case Format::BC5Unorm:
    case Format::BC7Unorm:
    case Format::BC7Srgb: return true;
    default: return false;
    }
}

// Size of one texel in bytes (0 for Undefined and block compressed formats: see image_size()). For D32FloatS8Uint this
// is the depth-plane size used for copies.
[[nodiscard]] constexpr uint32_t bytes_per_texel(Format format) noexcept {
    switch (format) {
    case Format::Undefined:
    case Format::BC1Unorm:
    case Format::BC1Srgb:
    case Format::BC3Unorm:
    case Format::BC3Srgb:
    case Format::BC5Unorm:
    case Format::BC7Unorm:
    case Format::BC7Srgb: return 0;
    case Format::R8Unorm: return 1;
    case Format::RG8Unorm:
    case Format::R16Float:
    case Format::D16Unorm: return 2;
    case Format::RGBA8Unorm:
    case Format::RGBA8Srgb:
    case Format::BGRA8Unorm:
    case Format::BGRA8Srgb:
    case Format::RG16Float:
    case Format::R32Float:
    case Format::R32Uint:
    case Format::RGB10A2Unorm:
    case Format::RG11B10Float:
    case Format::D32Float:
    case Format::D32FloatS8Uint: return 4;
    case Format::RGBA16Float:
    case Format::RG32Float: return 8;
    case Format::RGBA32Float: return 16;
    }
    return 0;
}

[[nodiscard]] constexpr bool is_depth_format(Format format) noexcept {
    return format == Format::D16Unorm || format == Format::D32Float || format == Format::D32FloatS8Uint;
}

[[nodiscard]] constexpr bool has_stencil(Format format) noexcept {
    return format == Format::D32FloatS8Uint;
}

[[nodiscard]] constexpr bool is_srgb_format(Format format) noexcept {
    return format == Format::RGBA8Srgb || format == Format::BGRA8Srgb || format == Format::BC1Srgb ||
           format == Format::BC3Srgb || format == Format::BC7Srgb;
}

inline constexpr uint32_t k_block_extent = 4; // texels per side of a compressed block

// Bytes of an image of one layer without gaps, as copies expect it. Compressed: whole blocks, also at the edges.
[[nodiscard]] constexpr uint64_t image_size(Format format, core::Extent3D extent) noexcept {
    if (!is_block_compressed(format)) {
        return uint64_t{extent.width} * extent.height * extent.depth * bytes_per_texel(format);
    }
    const auto blocks = [](uint32_t texels) { return (uint64_t{texels} + k_block_extent - 1) / k_block_extent; };
    const bool is_bc1 = format == Format::BC1Unorm || format == Format::BC1Srgb;
    return blocks(extent.width) * blocks(extent.height) * extent.depth * (is_bc1 ? 8 : 16);
}

} // namespace bytee::gpu
