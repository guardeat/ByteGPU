// Submits a command list with an open debug label (programmer error). CTest checks the assert. Needs a GPU.

#include <bytee/gpu/instance_factory.hpp>

#include <utility>

namespace core = bytee::core;
namespace gpu = bytee::gpu;

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink};
    const gpu::InstanceFactory factory{logger};

    gpu::Instance instance = factory.create_instance({}).value();
    gpu::Device device = instance.create_device({}).value();
    gpu::CommandList commands = device.begin_commands().value();
    commands.begin_debug_label("never closed");
    (void)device.submit(std::move(commands));
    return 0;
}
