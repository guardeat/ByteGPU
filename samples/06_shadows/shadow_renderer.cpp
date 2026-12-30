#include "shadow_renderer.hpp"

#include "lit.frag.hpp"
#include "lit.vert.hpp"
#include "shadow.vert.hpp"

#include <format>
#include <utility>

namespace bytee::samples {

namespace {

constexpr gpu::Format k_depth_format = gpu::Format::D32Float;
constexpr uint32_t k_vertices_per_box = 36;

// Matches Frame in shaders/shadows.glsl.
struct FrameConstants {
    Mat4 view_projection;
    std::array<Cascade, k_cascade_count> cascades;
    Vec3 camera_position;
    Vec3 camera_forward;
    Vec3 to_sun;
    Vec3 sky;
    ShadowView view = ShadowView::Lit;
};

// Matches PushConstants in shaders/shadows.glsl.
struct ShadowPushConstants {
    uint64_t frame = 0;
    uint64_t boxes = 0;
    uint32_t cascade = 0;
    uint32_t shadow_map = 0;
    uint32_t shadow_sampler = 0;
};

} // namespace

core::Result<ShadowRenderer> create_shadow_renderer(gpu::Device& device, gpu::Format color_format,
                                                    uint32_t frames_in_flight, std::span<const Box> boxes) {
    ShadowRenderer renderer;
    renderer.device_ = &device;
    BYTEE_TRY(renderer.create_pipelines(color_format));

    core::Result<gpu::Sampler> sampler = device.create_sampler({
        .address_u = gpu::AddressMode::ClampToEdge,
        .address_v = gpu::AddressMode::ClampToEdge,
        .compare = gpu::CompareOp::GreaterOrEqual, // reverse-Z: at least as near to the sun as the stored surface
        .debug_name = "shadow sampler",
    });
    if (!sampler) {
        return std::move(sampler).error();
    }
    renderer.shadow_sampler_ = std::move(*sampler);

    core::Result<gpu::Buffer> box_buffer =
        device.create_buffer({.size = boxes.size_bytes(),
                              .usage = gpu::BufferUsage::Storage | gpu::BufferUsage::CopyDst,
                              .debug_name = "boxes"});
    if (!box_buffer) {
        return std::move(box_buffer).error();
    }
    BYTEE_TRY(device.upload(*box_buffer, 0, std::as_bytes(boxes)));
    renderer.boxes_ = std::move(*box_buffer);
    renderer.box_count_ = static_cast<uint32_t>(boxes.size());

    for (uint32_t i = 0; i < frames_in_flight; ++i) {
        core::Result<gpu::Buffer> constants = device.create_buffer({.size = sizeof(FrameConstants),
                                                                    .usage = gpu::BufferUsage::Storage,
                                                                    .memory = gpu::MemoryLocation::Upload,
                                                                    .debug_name = "frame constants"});
        if (!constants) {
            return std::move(constants).error();
        }
        renderer.frame_buffers_.push_back(std::move(*constants));
    }
    return renderer;
}

core::Result<void> ShadowRenderer::create_pipelines(gpu::Format color_format) {
    core::Result<gpu::GraphicsPipeline> shadow = device_->create_graphics_pipeline({
        .vertex = {.spirv = shaders::shadow_vert},
        .depth_format = k_depth_format,
        .cull = gpu::CullMode::Back,
        .depth = {.test = true, .write = true, .bias = {.constant = 8.0f, .slope = 2.0f}, .clamp = true},
        .debug_name = "shadow map",
    });
    if (!shadow) {
        return std::move(shadow).error();
    }
    const std::array color_formats{color_format};
    core::Result<gpu::GraphicsPipeline> lighting = device_->create_graphics_pipeline({
        .vertex = {.spirv = shaders::lit_vert},
        .fragment = {.spirv = shaders::lit_frag},
        .color_formats = color_formats,
        .depth_format = k_depth_format,
        .cull = gpu::CullMode::Back,
        .depth = {.test = true, .write = true},
        .debug_name = "lighting",
    });
    if (!lighting) {
        return std::move(lighting).error();
    }
    shadow_pipeline_ = std::move(*shadow);
    lighting_pipeline_ = std::move(*lighting);
    return {};
}

core::Result<void> ShadowRenderer::add_passes(gpu::graph::RenderGraph& graph, gpu::graph::TextureRef target,
                                              const ShadowFrame& frame) {
    const Camera& camera = frame.camera;
    const FrameConstants constants{
        .view_projection = perspective_reverse_z(camera.vertical_fov, camera.aspect, camera.near) *
                           look_to(camera.position, camera.forward),
        .cascades = fit_cascades(camera, frame.to_sun, frame.cascades),
        .camera_position = camera.position,
        .camera_forward = camera.forward,
        .to_sun = frame.to_sun,
        .sky = {k_sky.r, k_sky.g, k_sky.b},
        .view = frame.view,
    };
    frame_index_ = (frame_index_ + 1) % static_cast<uint32_t>(frame_buffers_.size());
    BYTEE_TRY(device_->write(frame_buffers_[frame_index_], 0, std::as_bytes(std::span{&constants, 1})));

    resolution_ = frame.cascades.resolution;
    for (uint32_t i = 0; i < k_cascade_count; ++i) {
        cascade_passes_[i] = CascadePass{*this, i};
        graph.add_pass(std::format("Cascade {}", i), cascade_passes_[i]);
    }
    lighting_pass_ = LightingPass{*this, target};
    graph.add_pass("Lighting", lighting_pass_);
    return {};
}

void ShadowRenderer::draw_boxes(gpu::CommandList& commands, uint32_t cascade, uint32_t shadow_map) const {
    commands.push_constants(ShadowPushConstants{
        .frame = device_->info(frame_buffers_[frame_index_]).device_address,
        .boxes = device_->info(boxes_).device_address,
        .cascade = cascade,
        .shadow_map = shadow_map,
        .shadow_sampler = gpu::bindless_index(shadow_sampler_),
    });
    commands.draw(k_vertices_per_box, box_count_);
}

void ShadowRenderer::CascadePass::setup(gpu::graph::PassBuilder& builder) {
    if (index_ == 0) {
        renderer_->cascades_ = builder.create_texture(
            "cascades", {.extent = {.width = renderer_->resolution_, .height = renderer_->resolution_},
                         .array_layers = k_cascade_count,
                         .format = k_depth_format});
    }
    builder.depth_attachment({.texture = renderer_->cascades_, .array_layer = index_});
}

void ShadowRenderer::CascadePass::execute(gpu::graph::PassContext& context) {
    context.commands().bind_pipeline(renderer_->shadow_pipeline_);
    renderer_->draw_boxes(context.commands(), index_, 0);
}

void ShadowRenderer::LightingPass::setup(gpu::graph::PassBuilder& builder) {
    const gpu::graph::TextureRef depth =
        builder.create_texture("depth", {.extent = builder.desc(target_).extent, .format = k_depth_format});
    builder.read(renderer_->cascades_);
    builder.color_attachment({.texture = target_, .clear = k_sky});
    builder.depth_attachment({.texture = depth, .store = gpu::StoreOp::DontCare}); // only needed during the pass
}

void ShadowRenderer::LightingPass::execute(gpu::graph::PassContext& context) {
    context.commands().bind_pipeline(renderer_->lighting_pipeline_);
    renderer_->draw_boxes(context.commands(), 0, gpu::bindless_index(context.texture(renderer_->cascades_)));
}

} // namespace bytee::samples
