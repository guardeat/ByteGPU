// Renders into an array layer the texture does not have (programmer error). CTest checks the assert. Needs a GPU.

#include <bytee/gpu/instance_factory.hpp>

namespace core = bytee::core;
namespace gpu = bytee::gpu;

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink};
    const gpu::InstanceFactory factory{logger};

    gpu::Instance instance = factory.create_instance({}).value();
    gpu::Device device = instance.create_device({}).value();
    gpu::Texture target = device
                              .create_texture({.extent = {.width = 8, .height = 8},
                                               .array_layers = 2,
                                               .format = gpu::Format::RGBA8Unorm,
                                               .usage = gpu::TextureUsage::ColorAttachment,
                                               .debug_name = "layers"})
                              .value();
    gpu::CommandList commands = device.begin_commands().value();
    const gpu::ColorAttachment color{.texture = target, .array_layer = 2};
    commands.begin_render_pass({.colors = std::span{&color, 1}});
    return 0;
}
