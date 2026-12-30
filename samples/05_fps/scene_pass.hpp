#pragma once

// Draws the ground and every sphere (one instanced draw) into its target, with a depth buffer the graph provides.
// Sphere data is copied each frame into host-visible buffers, one per frame in flight (the swapchain's throttling
// keeps the GPU from reading one while it is rewritten), and read by the shader through its device address.

#include "sample_math.hpp"
#include "sphere_world.hpp"

#include <bytee/core/result.hpp>
#include <bytee/gpu/graph/render_graph.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace bytee::samples {

class ScenePass {
public:
    // Matches SphereInstance in shaders/scene.glsl.
    struct GpuSphere {
        Vec3 position;
        float radius = 0.0f;
        Vec3 color;
        float alpha = 1.0f;
    };

private:
    gpu::Device* device_ = nullptr;
    gpu::GraphicsPipeline sphere_pipeline_;
    gpu::GraphicsPipeline ground_pipeline_;
    gpu::Buffer mesh_positions_;
    gpu::Buffer mesh_indices_;
    uint32_t mesh_index_count_ = 0;
    std::vector<gpu::Buffer> instance_buffers_; // ring, one per frame in flight
    uint32_t frame_index_ = 0;
    std::vector<GpuSphere> staging_;

    gpu::graph::TextureRef target_;
    gpu::graph::TextureRef depth_;
    Mat4 view_projection_;
    Vec3 camera_position_;
    std::span<const Sphere> spheres_;

public:
    static constexpr gpu::ClearColor k_sky{0.55f, 0.72f, 0.92f, 1.0f}; // linear

    void set_target(gpu::graph::TextureRef target) noexcept { target_ = target; }
    void set_view(const Mat4& view_projection, Vec3 camera_position) noexcept {
        view_projection_ = view_projection;
        camera_position_ = camera_position;
    }
    // Must stay valid until the graph has recorded.
    void set_spheres(std::span<const Sphere> spheres) noexcept { spheres_ = spheres; }

    void setup(gpu::graph::PassBuilder& builder);
    void execute(gpu::graph::PassContext& context);

private:
    friend core::Result<ScenePass> create_scene_pass(gpu::Device& device, gpu::Format color_format,
                                                     uint32_t frames_in_flight, uint32_t max_spheres);

    ScenePass() noexcept = default;

    [[nodiscard]] core::Result<void> create_sphere_mesh(uint32_t stacks, uint32_t slices);
};

[[nodiscard]] core::Result<ScenePass> create_scene_pass(gpu::Device& device, gpu::Format color_format,
                                                        uint32_t frames_in_flight, uint32_t max_spheres);

} // namespace bytee::samples
