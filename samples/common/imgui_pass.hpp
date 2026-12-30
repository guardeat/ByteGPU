#pragma once

// Renders Dear ImGui with ByteGPU: a render graph pass that draws ImGui's draw data over its target. The font atlas
// is a bindless texture (ImTextureID = bindless index), vertices are pulled through a buffer device address and every
// draw command gets its own scissor rectangle.
//
// Per-frame vertex and index data live in host-visible buffers, one pair per frame in flight: the swapchain's frame
// throttling guarantees the GPU has finished with a pair before it is rewritten. Needs a current ImGui context.

#include <bytee/core/result.hpp>
#include <bytee/gpu/graph/render_graph.hpp>

#include <cstdint>
#include <vector>

namespace bytee::samples {

class ImGuiPass {
private:
    struct FrameBuffers {
        gpu::Buffer vertices;
        gpu::Buffer indices;
    };

    gpu::Device* device_ = nullptr;
    gpu::GraphicsPipeline pipeline_;
    gpu::Sampler sampler_;
    gpu::Texture font_atlas_;
    std::vector<FrameBuffers> frames_; // ring, one entry per frame in flight
    uint32_t frame_index_ = 0;
    gpu::graph::TextureRef target_;

public:
    void set_target(gpu::graph::TextureRef target) noexcept { target_ = target; }

    void setup(gpu::graph::PassBuilder& builder);
    void execute(gpu::graph::PassContext& context);

private:
    friend core::Result<ImGuiPass> create_imgui_pass(gpu::Device& device, gpu::Format color_format,
                                                     uint32_t frames_in_flight);

    ImGuiPass() noexcept = default;

    // Grows `buffer` (recreating it) to hold at least `size` bytes.
    [[nodiscard]] core::Result<void> reserve(gpu::Buffer& buffer, uint64_t size, core::Flags<gpu::BufferUsage> usage);
};

// Creates the pipeline for `color_format` targets and uploads ImGui's font atlas.
[[nodiscard]] core::Result<ImGuiPass> create_imgui_pass(gpu::Device& device, gpu::Format color_format,
                                                        uint32_t frames_in_flight);

} // namespace bytee::samples
