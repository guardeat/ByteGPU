// Generates mips of an integer texture (programmer error: integers cannot be filtered). CTest checks the assert. Needs
// a GPU.

#include <bytee/gpu/instance_factory.hpp>

namespace core = bytee::core;
namespace gpu = bytee::gpu;

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink};
    const gpu::InstanceFactory factory{logger};

    gpu::Instance instance = factory.create_instance({}).value();
    gpu::Device device = instance.create_device({}).value();
    gpu::Texture texture = device
                               .create_texture({.extent = {.width = 8, .height = 8},
                                                .mip_levels = 4,
                                                .format = gpu::Format::R32Uint,
                                                .usage = gpu::TextureUsage::CopyDst,
                                                .debug_name = "integers"})
                               .value();
    gpu::CommandList commands = device.begin_commands().value();
    commands.generate_mips(texture);
    return 0;
}
