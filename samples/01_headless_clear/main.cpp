// Renders without a window: a render graph pass clears a texture, which is read back and written to a PPM image.
//   01_headless_clear [output.ppm]

#include "ppm.hpp"

#include <bytee/core/log.hpp>
#include <bytee/gpu/graph/render_graph.hpp>
#include <bytee/gpu/instance_factory.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace core = bytee::core;
namespace gpu = bytee::gpu;

namespace {

constexpr uint32_t k_width = 256;
constexpr uint32_t k_height = 256;

// Clears its target: the graph begins the render pass with the attachment's clear color, nothing else to record.
class ClearPass {
private:
    gpu::graph::TextureRef target_;

public:
    void set_target(gpu::graph::TextureRef target) noexcept { target_ = target; }

    void setup(gpu::graph::PassBuilder& builder) {
        builder.color_attachment({.texture = target_, .clear = {0.10f, 0.35f, 0.80f, 1.0f}});
    }
    void execute(gpu::graph::PassContext& /*context*/) {}
};

core::Result<std::vector<std::byte>> render_image(gpu::Device& device) {
    core::Result<gpu::Texture> target = device.create_texture({
        .extent = {.width = k_width, .height = k_height},
        .format = gpu::Format::RGBA8Srgb,
        .usage = gpu::TextureUsage::ColorAttachment | gpu::TextureUsage::CopySrc,
        .debug_name = "headless target",
    });
    if (!target) {
        return std::move(target).error();
    }

    gpu::graph::RenderGraph graph{device};
    ClearPass clear;
    clear.set_target(graph.import_texture(
        "target", *target, {.before = gpu::ResourceState::Undefined, .after = gpu::ResourceState::CopySrc}));
    graph.add_pass("Clear", clear);
    BYTEE_TRY(graph.execute());

    std::vector<std::byte> pixels(std::size_t{k_width} * k_height * 4);
    BYTEE_TRY(device.download(*target, pixels, {.before = gpu::ResourceState::CopySrc}));
    return pixels;
}

} // namespace

int main(int argc, char** argv) {
    core::ConsoleLogSink sink;
    core::Logger logger{sink, core::LogLevel::Info};
    const std::string output = argc > 1 ? argv[1] : "headless_clear.ppm";

    const gpu::InstanceFactory factory{logger};
    core::Result<gpu::Instance> instance =
        factory.create_instance({.app_name = "01_headless_clear", .enable_validation = true});
    if (!instance) {
        logger.error("cannot create an instance: {}", instance.error().message());
        return 1;
    }
    core::Result<gpu::Device> device = instance->create_device({.debug_name = "Headless Device"});
    if (!device) {
        logger.error("cannot create a device: {}", device.error().message());
        return 1;
    }

    core::Result<std::vector<std::byte>> pixels = render_image(*device);
    if (!pixels) {
        logger.error("rendering failed: {}", pixels.error().message());
        return 1;
    }
    if (!bytee::samples::write_ppm(output, k_width, k_height, *pixels)) {
        logger.error("cannot write '{}'", output);
        return 1;
    }
    logger.info("rendered {}x{} on {} without a window -> {}", k_width, k_height, device->adapter().name, output);
    return 0;
}
