#pragma once

// Value types of the render graph: resource references and descriptions, attachments, and the read-only views a built
// graph exposes.

#include <bytee/core/flags.hpp>
#include <bytee/core/types.hpp>
#include <bytee/gpu/buffer.hpp>
#include <bytee/gpu/command_list.hpp>
#include <bytee/gpu/handles.hpp>
#include <bytee/gpu/texture.hpp>

#include <compare>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace bytee::gpu::graph {

inline constexpr uint32_t k_invalid_graph_index = ~0u;

// Reference to a graph resource: an index into the graph that created it, valid until its next reset().
template <class Tag_>
class GraphRef {
private:
    uint32_t index_ = k_invalid_graph_index;

public:
    constexpr GraphRef() noexcept = default;
    constexpr explicit GraphRef(uint32_t index) noexcept
        : index_(index) {}

    [[nodiscard]] constexpr bool is_valid() const noexcept { return index_ != k_invalid_graph_index; }
    [[nodiscard]] constexpr uint32_t index() const noexcept { return index_; }

    friend constexpr bool operator==(GraphRef, GraphRef) noexcept = default;
};

struct GraphTextureTag;
struct GraphBufferTag;
using TextureRef = GraphRef<GraphTextureTag>;
using BufferRef = GraphRef<GraphBufferTag>;

// Shape of a graph texture. Transient textures get their usage flags from the accesses declared on them.
struct TextureDesc {
    gpu::TextureDimension dimension = gpu::TextureDimension::Texture2D;
    core::Extent3D extent;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    uint32_t sample_count = 1; // more: a multisampled render target (gpu::TextureDesc)
    gpu::Format format = gpu::Format::Undefined;

    friend constexpr bool operator==(const TextureDesc&, const TextureDesc&) noexcept = default;
};

// Mip levels and array layers of a texture, as actual counts. Buffers and plain textures have one of each.
struct TextureRange {
    uint32_t base_mip_level = 0;
    uint32_t mip_level_count = 1;
    uint32_t base_array_layer = 0;
    uint32_t array_layer_count = 1;

    friend constexpr bool operator==(const TextureRange&, const TextureRange&) noexcept = default;
};

[[nodiscard]] constexpr TextureRange whole_range(const TextureDesc& desc) noexcept {
    return {.mip_level_count = desc.mip_levels, .array_layer_count = desc.array_layers};
}

// Transient buffers live in device memory; CPU-visible buffers are imported.
struct BufferDesc {
    uint64_t size = 0;

    friend constexpr bool operator==(const BufferDesc&, const BufferDesc&) noexcept = default;
};

// States of an imported resource at the graph's boundaries: the graph transitions it from `before` on first use and
// leaves it in `after` when the graph has executed.
struct ImportedStates {
    gpu::ResourceState before = gpu::ResourceState::Undefined;
    gpu::ResourceState after = gpu::ResourceState::ShaderRead;
};

// Render targets of a pass, each one mip level of one array layer: the graph begins and ends the render pass around
// execute().
struct ColorAttachment {
    TextureRef texture;
    uint32_t mip_level = 0;
    uint32_t array_layer = 0;
    gpu::LoadOp load = gpu::LoadOp::Clear;
    gpu::StoreOp store = gpu::StoreOp::Store;
    gpu::ClearColor clear;
};

struct DepthAttachment {
    TextureRef texture;
    uint32_t mip_level = 0;
    uint32_t array_layer = 0;
    gpu::LoadOp load = gpu::LoadOp::Clear;
    gpu::StoreOp store = gpu::StoreOp::Store;
    float clear_depth = 0.0f; // reverse-Z: 0 is far
    uint32_t clear_stencil = 0;
};

enum class ResourceKind : uint8_t {
    Texture,
    Buffer,
};

// One resource used by one pass, in one state.
struct ResourceAccess {
    ResourceKind kind = ResourceKind::Texture;
    uint32_t resource = k_invalid_graph_index; // TextureRef / BufferRef index
    gpu::ResourceState state = gpu::ResourceState::Undefined;
    bool writes = false;
    // Textures: the part used (attachments use one mip and layer, everything else the whole texture).
    TextureRange range{};

    friend constexpr bool operator==(const ResourceAccess&, const ResourceAccess&) noexcept = default;
};

// A state transition the graph records before a pass (or after the last one, for imported resources).
struct GraphBarrier {
    ResourceKind kind = ResourceKind::Texture;
    uint32_t resource = k_invalid_graph_index;
    gpu::ResourceState before = gpu::ResourceState::Undefined;
    gpu::ResourceState after = gpu::ResourceState::Undefined;
    TextureRange range{}; // textures: the part that changes state

    friend constexpr bool operator==(const GraphBarrier&, const GraphBarrier&) noexcept = default;
};

// How long the GPU worked on a pass, with its barriers. Passes may overlap on the GPU: then a pass's time is how much
// later it finished than the one before.
struct PassTime {
    std::string_view name;
    double milliseconds = 0.0;
};

// Read-only views of a built graph (debugging, tools, tests). Valid until the graph changes.
struct PassView {
    std::string_view name;
    std::span<const ResourceAccess> accesses;
    std::span<const ColorAttachment> colors;
    std::optional<DepthAttachment> depth;
    bool culled = false;                    // after compile(): nothing needs its results, it does not execute
    std::span<const GraphBarrier> barriers; // after compile(): recorded before the pass
};

struct TextureView {
    std::string_view name;
    TextureDesc desc;
    std::optional<gpu::TextureHandle> imported; // empty for transient textures
    ImportedStates states;                      // imported textures only
    core::Flags<gpu::TextureUsage> usage;       // after compile(): transient textures only
    bool used = false;                          // after compile(): accessed by a pass that executes
};

struct BufferView {
    std::string_view name;
    BufferDesc desc;
    std::optional<gpu::BufferHandle> imported; // empty for transient buffers
    ImportedStates states;                     // imported buffers only
    core::Flags<gpu::BufferUsage> usage;       // after compile(): transient buffers only
    bool used = false;                         // after compile(): accessed by a pass that executes
};

} // namespace bytee::gpu::graph
