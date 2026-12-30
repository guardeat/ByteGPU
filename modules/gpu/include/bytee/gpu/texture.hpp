#pragma once

#include <bytee/core/flags.hpp>
#include <bytee/core/types.hpp>
#include <bytee/gpu/format.hpp>

#include <cstdint>
#include <string>
#include <string_view>

namespace bytee::gpu {

enum class TextureUsage : uint32_t {
    Sampled = 1u << 0,
    Storage = 1u << 1,
    ColorAttachment = 1u << 2,
    DepthStencilAttachment = 1u << 3,
    CopySrc = 1u << 4,
    CopyDst = 1u << 5,
};
BYTEE_ENABLE_FLAGS(TextureUsage)

enum class TextureDimension : uint8_t {
    Texture2D,   // with optional array layers
    TextureCube, // square, 6 layers: one per CubeFace
    Texture3D,
};

struct TextureDesc {
    TextureDimension dimension = TextureDimension::Texture2D;
    core::Extent3D extent;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1; // cube: k_cube_face_count; 3D: 1
    // More than 1 (2, 4, 8): a multisampled render target. 2D, one mip and layer, no storage or copies: shaders read
    // its samples (bytee_load_2d_ms). 4 works on every GPU, others may give NotSupported.
    uint32_t sample_count = 1;
    Format format = Format::Undefined;
    core::Flags<TextureUsage> usage;
    std::string_view debug_name;
};

struct TextureInfo {
    TextureDimension dimension = TextureDimension::Texture2D;
    core::Extent3D extent;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    uint32_t sample_count = 1;
    Format format = Format::Undefined;
    core::Flags<TextureUsage> usage;
    // CommandList::generate_mips(): 2D and cube textures with CopyDst usage in a format this GPU can filter (on common
    // desktop GPUs every color format but integers; never depth).
    bool can_generate_mips = false;
    std::string debug_name;
};

// Number of mip levels of a full chain for `extent` (1x1 included).
[[nodiscard]] constexpr uint32_t full_mip_count(core::Extent3D extent) noexcept {
    uint32_t largest = extent.width > extent.height ? extent.width : extent.height;
    largest = largest > extent.depth ? largest : extent.depth;
    uint32_t levels = 1;
    while (largest > 1) {
        largest >>= 1u;
        ++levels;
    }
    return levels;
}

// Size of one mip level: every dimension halves per level (rounded down) and stays at least 1.
[[nodiscard]] constexpr core::Extent3D mip_extent(core::Extent3D extent, uint32_t mip_level) noexcept {
    const auto reduce = [mip_level](uint32_t size) {
        const uint32_t reduced = mip_level < 32 ? size >> mip_level : 0;
        return reduced > 0 ? reduced : 1;
    };
    return {.width = reduce(extent.width), .height = reduce(extent.height), .depth = reduce(extent.depth)};
}

} // namespace bytee::gpu
