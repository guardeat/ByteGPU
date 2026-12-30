#include "graph_compiler.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace bytee::gpu::graph::detail {

core::Flags<gpu::TextureUsage> texture_usage(gpu::ResourceState state) noexcept {
    using gpu::ResourceState;
    using gpu::TextureUsage;
    switch (state) {
    case ResourceState::General: return TextureUsage::Storage | TextureUsage::Sampled;
    case ResourceState::CopySrc: return TextureUsage::CopySrc;
    case ResourceState::CopyDst: return TextureUsage::CopyDst;
    case ResourceState::ShaderRead: return TextureUsage::Sampled;
    case ResourceState::ShaderWrite: return TextureUsage::Storage;
    case ResourceState::ColorAttachment: return TextureUsage::ColorAttachment;
    case ResourceState::DepthWrite: return TextureUsage::DepthStencilAttachment;
    case ResourceState::DepthRead: return TextureUsage::DepthStencilAttachment | TextureUsage::Sampled;
    default: return {};
    }
}

core::Flags<gpu::BufferUsage> buffer_usage(gpu::ResourceState state) noexcept {
    using gpu::BufferUsage;
    using gpu::ResourceState;
    switch (state) {
    case ResourceState::General:
    case ResourceState::ShaderRead:
    case ResourceState::ShaderWrite: return BufferUsage::Storage;
    case ResourceState::CopySrc: return BufferUsage::CopySrc;
    case ResourceState::CopyDst: return BufferUsage::CopyDst;
    case ResourceState::VertexBuffer: return BufferUsage::Vertex;
    case ResourceState::IndexBuffer: return BufferUsage::Index;
    case ResourceState::IndirectBuffer: return BufferUsage::Indirect;
    case ResourceState::UniformBuffer: return BufferUsage::Uniform;
    default: return {};
    }
}

namespace {

// Joins barriers (from index `first` on, ordered by mip level) that differ only in covering successive mip levels.
void merge_mip_levels(std::vector<GraphBarrier>& barriers, std::size_t first) {
    std::size_t kept = first;
    for (std::size_t i = first; i < barriers.size(); ++i) {
        const GraphBarrier barrier = barriers[i];
        const auto merged = std::span{barriers}.subspan(first, kept - first);
        const auto below = std::ranges::find_if(merged, [&](const GraphBarrier& other) {
            return other.before == barrier.before && other.range.base_array_layer == barrier.range.base_array_layer &&
                   other.range.array_layer_count == barrier.range.array_layer_count &&
                   other.range.base_mip_level + other.range.mip_level_count == barrier.range.base_mip_level;
        });
        if (below != merged.end()) {
            ++below->range.mip_level_count;
        } else {
            barriers[kept++] = barrier;
        }
    }
    barriers.resize(kept);
}

} // namespace

core::Result<void> GraphCompiler::compile(const GraphPasses& passes, const GraphResources& resources,
                                          const gpu::Device& device, GraphSchedule& schedule) {
    schedule.clear();
    schedule.passes.resize(passes.count());
    schedule.textures.resize(resources.texture_count());
    schedule.buffers.resize(resources.buffer_count());

    tracker_.reset(resources);
    cull(passes, resources, schedule);
    tracker_.reset(resources); // state tracking starts over for the barrier pass
    for (uint32_t index = 0; index < passes.count(); ++index) {
        schedule.passes[index].first_barrier = static_cast<uint32_t>(schedule.barriers.size());
        if (schedule.passes[index].culled) {
            continue;
        }
        BYTEE_TRY(validate_pass(passes, passes.pass(index), resources, device));
        BYTEE_TRY(schedule_pass(passes, index, resources, schedule));
        schedule.passes[index].barrier_count =
            static_cast<uint32_t>(schedule.barriers.size()) - schedule.passes[index].first_barrier;
    }
    add_final_barriers(resources, schedule);
    return {};
}

// Last pass first: a pass executes if it writes an imported resource or something a later executing pass uses.
// Everything an executing pass touches is needed (writes too: they may update only part of it).
void GraphCompiler::cull(const GraphPasses& passes, const GraphResources& resources, GraphSchedule& schedule) {
    for (uint32_t index = passes.count(); index-- > 0;) {
        const std::span<const ResourceAccess> accesses = passes.accesses(passes.pass(index));
        const bool culled = std::ranges::none_of(accesses, [&](const ResourceAccess& access) {
            if (!access.writes) {
                return false;
            }
            bool needed = resources.is_imported(access.kind, access.resource);
            tracker_.for_each(access,
                              [&](const StateTracker::Entry& entry, uint32_t, uint32_t) { needed |= entry.needed; });
            return needed;
        });
        schedule.passes[index].culled = culled;
        if (!culled) {
            for (const ResourceAccess& access : accesses) {
                tracker_.for_each(access, [](StateTracker::Entry& entry, uint32_t, uint32_t) { entry.needed = true; });
            }
        }
    }
}

// Everything a pass reads from a transient must have been written: for a texture array, every layer.
core::Result<void> GraphCompiler::check_written(const ResourceAccess& access, std::string_view pass_name,
                                                const GraphResources& resources) {
    struct Subresource {
        uint32_t mip_level = 0;
        uint32_t array_layer = 0;
    };
    std::optional<Subresource> unwritten; // the first one
    tracker_.for_each(access, [&](const StateTracker::Entry& entry, uint32_t mip_level, uint32_t array_layer) {
        if (entry.state == gpu::ResourceState::Undefined && !unwritten) {
            unwritten = Subresource{.mip_level = mip_level, .array_layer = array_layer};
        }
    });
    if (!unwritten) {
        return {};
    }
    const bool single = access.range.mip_level_count == 1 && access.range.array_layer_count == 1;
    return core::make_error(
        core::ErrorCode::InvalidArgument, "render graph: pass '{}' reads '{}'{} before any pass writes it", pass_name,
        resources.name(access.kind, access.resource),
        single ? "" : std::format(" (mip {}, layer {})", unwritten->mip_level, unwritten->array_layer));
}

core::Result<void> GraphCompiler::schedule_pass(const GraphPasses& passes, uint32_t index,
                                                const GraphResources& resources, GraphSchedule& schedule) {
    const GraphPasses::Pass& pass = passes.pass(index);
    const std::string_view pass_name = passes.name(pass);
    for (const ResourceAccess& access : passes.accesses(pass)) {
        const bool imported = resources.is_imported(access.kind, access.resource);
        const std::string_view resource_name = resources.name(access.kind, access.resource);
        if (!imported && !access.writes) {
            BYTEE_TRY(check_written(access, pass_name, resources));
        }
        if (access.kind == ResourceKind::Texture) {
            GraphSchedule::TextureUse& use = schedule.textures[access.resource];
            use.used = true;
            if (!imported) {
                const core::Flags<gpu::TextureUsage> usage = texture_usage(access.state);
                if (usage.none()) {
                    return core::make_error(core::ErrorCode::InvalidArgument,
                                            "render graph: pass '{}' uses transient texture '{}' in state {}, which "
                                            "only imported textures can be in",
                                            pass_name, resource_name, gpu::to_string(access.state));
                }
                use.usage |= usage;
            }
        } else {
            GraphSchedule::BufferUse& use = schedule.buffers[access.resource];
            use.used = true;
            if (!imported) {
                const core::Flags<gpu::BufferUsage> usage = buffer_usage(access.state);
                if (usage.none()) {
                    return core::make_error(core::ErrorCode::InvalidArgument,
                                            "render graph: pass '{}' uses transient buffer '{}' in state {}, which "
                                            "only imported buffers can be in",
                                            pass_name, resource_name, gpu::to_string(access.state));
                }
                use.usage |= usage;
            }
        }
        add_barriers(schedule, access);
    }
    return {};
}

// Imported resources end in their `after` state, also those no executing pass touched.
void GraphCompiler::add_final_barriers(const GraphResources& resources, GraphSchedule& schedule) {
    schedule.first_final_barrier = static_cast<uint32_t>(schedule.barriers.size());
    for (uint32_t i = 0; i < resources.texture_count(); ++i) {
        if (resources.texture(i).imported) {
            add_barriers(schedule, {.kind = ResourceKind::Texture,
                                    .resource = i,
                                    .state = resources.texture(i).states.after,
                                    .range = whole_range(resources.texture(i).desc)});
        }
    }
    for (uint32_t i = 0; i < resources.buffer_count(); ++i) {
        if (resources.buffer(i).imported) {
            add_barriers(schedule,
                         {.kind = ResourceKind::Buffer, .resource = i, .state = resources.buffer(i).states.after});
        }
    }
}

// Same state with reads on both sides: nothing to wait for. Otherwise the state changes, or a write must be made
// visible to the next access (or protected from a later write). Neighbours coming from the same state share a barrier:
// layers of one mip level first, then mip levels with the same layers; a texture in one state gets exactly one.
void GraphCompiler::add_barriers(GraphSchedule& schedule, const ResourceAccess& access) {
    const std::size_t first = schedule.barriers.size(); // only barriers of this access can grow
    const auto extend = [&](gpu::ResourceState before, uint32_t mip_level, uint32_t array_layer) {
        if (schedule.barriers.size() == first) {
            return false;
        }
        GraphBarrier& last = schedule.barriers.back();
        TextureRange& range = last.range;
        if (last.before != before || range.base_mip_level != mip_level ||
            range.base_array_layer + range.array_layer_count != array_layer) {
            return false;
        }
        ++range.array_layer_count;
        return true;
    };
    tracker_.for_each(access, [&](StateTracker::Entry& entry, uint32_t mip_level, uint32_t array_layer) {
        const bool needs_barrier = entry.state != access.state || entry.written || access.writes;
        if (needs_barrier && !extend(entry.state, mip_level, array_layer)) {
            schedule.barriers.push_back({.kind = access.kind,
                                         .resource = access.resource,
                                         .before = entry.state,
                                         .after = access.state,
                                         .range = {.base_mip_level = mip_level, .base_array_layer = array_layer}});
        }
        entry.state = access.state;
        entry.written = access.writes;
    });
    merge_mip_levels(schedule.barriers, first);
}

core::Result<void> validate_pass(const GraphPasses& passes, const GraphPasses::Pass& pass,
                                 const GraphResources& resources, const gpu::Device& device) {
    const std::string_view pass_name = passes.name(pass);

    // Render targets of one pass share the render area and the sample count.
    struct Target {
        TextureRef texture;
        core::Extent3D extent;
        uint32_t sample_count = 1;
    };
    std::optional<Target> first;
    const auto check_shape = [&](TextureRef texture, uint32_t mip_level) -> core::Result<void> {
        const TextureDesc& desc = resources.texture(texture.index()).desc;
        const Target target{
            .texture = texture, .extent = gpu::mip_extent(desc.extent, mip_level), .sample_count = desc.sample_count};
        if (!first) {
            first = target;
            return {};
        }
        if (first->extent.width != target.extent.width || first->extent.height != target.extent.height) {
            return core::make_error(
                core::ErrorCode::InvalidArgument,
                "render graph: pass '{}' has attachments of different sizes ('{}' {}x{}, '{}' {}x{})", pass_name,
                resources.name(ResourceKind::Texture, first->texture.index()), first->extent.width,
                first->extent.height, resources.name(ResourceKind::Texture, texture.index()), target.extent.width,
                target.extent.height);
        }
        if (first->sample_count != target.sample_count) {
            return core::make_error(
                core::ErrorCode::InvalidArgument,
                "render graph: pass '{}' has attachments of different sample counts ('{}' {}, '{}' {})", pass_name,
                resources.name(ResourceKind::Texture, first->texture.index()), first->sample_count,
                resources.name(ResourceKind::Texture, texture.index()), target.sample_count);
        }
        return {};
    };
    for (const ColorAttachment& color : passes.colors(pass)) {
        BYTEE_TRY(check_shape(color.texture, color.mip_level));
    }
    if (pass.depth) {
        BYTEE_TRY(check_shape(pass.depth->texture, pass.depth->mip_level));
    }

    // Imported resources must have been created with the usage their states need (transients get it automatically).
    for (const ResourceAccess& access : passes.accesses(pass)) {
        if (access.state == gpu::ResourceState::General || !resources.is_imported(access.kind, access.resource)) {
            continue;
        }
        bool supported = true;
        if (access.kind == ResourceKind::Texture) {
            // DepthRead may be depth testing only: sampling usage is the RHI's to check.
            const core::Flags<gpu::TextureUsage> needed = access.state == gpu::ResourceState::DepthRead
                                                              ? gpu::TextureUsage::DepthStencilAttachment
                                                              : texture_usage(access.state);
            supported = device.info(*resources.texture(access.resource).imported).usage.has(needed);
        } else {
            supported = device.info(*resources.buffer(access.resource).imported).usage.has(buffer_usage(access.state));
        }
        if (!supported) {
            return core::make_error(core::ErrorCode::InvalidArgument,
                                    "render graph: pass '{}' uses '{}' as {}, but it was created without the usage "
                                    "flags that state needs",
                                    pass_name, resources.name(access.kind, access.resource),
                                    gpu::to_string(access.state));
        }
    }
    return {};
}

} // namespace bytee::gpu::graph::detail
