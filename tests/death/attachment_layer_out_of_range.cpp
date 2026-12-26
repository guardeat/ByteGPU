// Renders into an array layer the texture does not have (programmer error). CTest checks the assert. Needs a GPU.

#include <bytee/render/rhi/instance_factory.hpp>

namespace core = bytee::core;
namespace rhi = bytee::render::rhi;

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink};
    const rhi::InstanceFactory factory{logger};

    rhi::Instance instance = factory.create_instance({}).value();
    rhi::Device device = instance.create_device({}).value();
    rhi::Texture target = device
                              .create_texture({.extent = {.width = 8, .height = 8},
                                               .array_layers = 2,
                                               .format = rhi::Format::RGBA8Unorm,
                                               .usage = rhi::TextureUsage::ColorAttachment,
                                               .debug_name = "layers"})
                              .value();
    rhi::CommandList commands = device.begin_commands().value();
    const rhi::ColorAttachment color{.texture = target, .array_layer = 2};
    commands.begin_render_pass({.colors = std::span{&color, 1}});
    return 0;
}
