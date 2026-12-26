#pragma once

// Draws a box scene lit by a sun with cascaded shadow maps: one graph pass per cascade, each into its own layer of a
// depth array, then one pass that lights the scene and reads the whole array. Needs no window.

#include "box_scene.hpp"
#include "cascades.hpp"

#include <bytee/core/result.hpp>
#include <bytee/render/graph/render_graph.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace bytee::samples {

enum class ShadowView : uint32_t {
    Lit,
    SunVisibility, // white: the sun reaches the surface, black: it does not
    Cascades,      // lit, tinted by cascade
};

struct ShadowFrame {
    Camera camera;
    Vec3 to_sun{0.0f, 1.0f, 0.0f}; // normalized
    CascadeSettings cascades;
    ShadowView view = ShadowView::Lit;
};

class ShadowRenderer {
private:
    class CascadePass {
    private:
        ShadowRenderer* renderer_ = nullptr;
        uint32_t index_ = 0;

    public:
        CascadePass() noexcept = default;
        CascadePass(ShadowRenderer& renderer, uint32_t index) noexcept
            : renderer_(&renderer)
            , index_(index) {}

        void setup(render::PassBuilder& builder);
        void execute(render::PassContext& context);
    };

    class LightingPass {
    private:
        ShadowRenderer* renderer_ = nullptr;
        render::TextureRef target_;

    public:
        LightingPass() noexcept = default;
        LightingPass(ShadowRenderer& renderer, render::TextureRef target) noexcept
            : renderer_(&renderer)
            , target_(target) {}

        void setup(render::PassBuilder& builder);
        void execute(render::PassContext& context);
    };

    render::rhi::Device* device_ = nullptr;
    render::rhi::GraphicsPipeline shadow_pipeline_;
    render::rhi::GraphicsPipeline lighting_pipeline_;
    render::rhi::Sampler shadow_sampler_;
    render::rhi::Buffer boxes_;
    uint32_t box_count_ = 0;
    std::vector<render::rhi::Buffer> frame_buffers_; // ring, one per frame in flight
    uint32_t frame_index_ = 0;

    // The frame being recorded.
    uint32_t resolution_ = 0;
    render::TextureRef cascades_;
    std::array<CascadePass, k_cascade_count> cascade_passes_;
    LightingPass lighting_pass_;

public:
    static constexpr render::rhi::ClearColor k_sky{0.55f, 0.72f, 0.92f, 1.0f}; // linear

    // Uploads the frame's constants and adds the passes; the graph must record before the next call.
    [[nodiscard]] core::Result<void> add_passes(render::RenderGraph& graph, render::TextureRef target,
                                                const ShadowFrame& frame);

private:
    friend core::Result<ShadowRenderer> create_shadow_renderer(render::rhi::Device& device,
                                                               render::rhi::Format color_format,
                                                               uint32_t frames_in_flight, std::span<const Box> boxes);

    ShadowRenderer() noexcept = default;

    [[nodiscard]] core::Result<void> create_pipelines(render::rhi::Format color_format);
    void draw_boxes(render::rhi::CommandList& commands, uint32_t cascade, uint32_t shadow_map) const;
};

[[nodiscard]] core::Result<ShadowRenderer> create_shadow_renderer(render::rhi::Device& device,
                                                                  render::rhi::Format color_format,
                                                                  uint32_t frames_in_flight,
                                                                  std::span<const Box> boxes);

} // namespace bytee::samples
