// Generates mips of an integer texture (programmer error: integers cannot be filtered). CTest checks the assert. Needs
// a GPU.

#include <bytee/render/rhi/instance_factory.hpp>

namespace core = bytee::core;
namespace rhi = bytee::render::rhi;

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink};
    const rhi::InstanceFactory factory{logger};

    rhi::Instance instance = factory.create_instance({}).value();
    rhi::Device device = instance.create_device({}).value();
    rhi::Texture texture = device
                               .create_texture({.extent = {.width = 8, .height = 8},
                                                .mip_levels = 4,
                                                .format = rhi::Format::R32Uint,
                                                .usage = rhi::TextureUsage::CopyDst,
                                                .debug_name = "integers"})
                               .value();
    rhi::CommandList commands = device.begin_commands().value();
    commands.generate_mips(texture);
    return 0;
}
