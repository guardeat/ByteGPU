#pragma once

#include "graph_resources.hpp"

#include <bytee/gpu/graph/graph_types.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bytee::gpu::graph::detail {

// What the compiler knows about every mip level and layer of every texture (and about every buffer) while it walks the
// passes. Keeps its storage between frames (no allocation once warm).
class StateTracker {
public:
    struct Entry {
        gpu::ResourceState state = gpu::ResourceState::Undefined;
        bool written = false; // the last access wrote (or, for imported resources, unknown work outside the graph)
        bool needed = false;  // culling: read or written by a pass that executes
    };

private:
    struct Block { // a resource's entries: all mips of layer 0, then of layer 1, ...
        std::size_t first = 0;
        uint32_t mip_levels = 1;
    };

    std::vector<Block> textures_;
    std::vector<Block> buffers_;
    std::vector<Entry> entries_;

public:
    // Transients start Undefined; imported resources start in `before`, and earlier work outside the graph counts as a
    // write (so the first access always waits for it).
    void reset(const GraphResources& resources) {
        textures_.clear();
        buffers_.clear();
        entries_.clear();
        for (uint32_t i = 0; i < resources.texture_count(); ++i) {
            const GraphResources::Texture& texture = resources.texture(i);
            textures_.push_back({.first = entries_.size(), .mip_levels = texture.desc.mip_levels});
            entries_.resize(entries_.size() + std::size_t{texture.desc.mip_levels} * texture.desc.array_layers,
                            initial_entry(texture.imported.has_value(), texture.states));
        }
        for (uint32_t i = 0; i < resources.buffer_count(); ++i) {
            const GraphResources::Buffer& buffer = resources.buffer(i);
            buffers_.push_back({.first = entries_.size()});
            entries_.push_back(initial_entry(buffer.imported.has_value(), buffer.states));
        }
    }

    [[nodiscard]] Entry& at(ResourceKind kind, uint32_t resource, uint32_t mip_level, uint32_t array_layer) noexcept {
        const Block& block = kind == ResourceKind::Texture ? textures_[resource] : buffers_[resource];
        return entries_[block.first + std::size_t{array_layer} * block.mip_levels + mip_level];
    }

    // Calls function(entry, mip level, array layer) for everything `access` touches.
    template <std::invocable<Entry&, uint32_t, uint32_t> Function_>
    void for_each(const ResourceAccess& access, Function_&& function) {
        const TextureRange& range = access.range;
        for (uint32_t mip = range.base_mip_level; mip < range.base_mip_level + range.mip_level_count; ++mip) {
            for (uint32_t layer = range.base_array_layer; layer < range.base_array_layer + range.array_layer_count;
                 ++layer) {
                function(at(access.kind, access.resource, mip, layer), mip, layer);
            }
        }
    }

private:
    [[nodiscard]] static Entry initial_entry(bool imported, const ImportedStates& states) noexcept {
        return imported ? Entry{.state = states.before, .written = true} : Entry{};
    }
};

} // namespace bytee::gpu::graph::detail
