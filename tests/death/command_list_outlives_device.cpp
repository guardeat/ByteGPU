// Destroys a Device while a CommandList is still alive (programmer error). CTest checks the report and the assert.
// Needs a GPU.

#include <bytee/gpu/instance_factory.hpp>

#include <optional>

namespace core = bytee::core;
namespace gpu = bytee::gpu;

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink};
    const gpu::InstanceFactory factory{logger};

    gpu::Instance instance = factory.create_instance({}).value();
    std::optional<gpu::Device> device = instance.create_device({.debug_name = "Busy Device"}).value();
    gpu::CommandList commands = device->begin_commands().value();
    device.reset(); // wrong order: the command list is still alive
    return 0;
}
