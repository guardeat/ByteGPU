// Dispatches without binding a compute pipeline (programmer error). CTest checks the assert. Needs a GPU.

#include <bytee/gpu/instance_factory.hpp>

namespace core = bytee::core;
namespace gpu = bytee::gpu;

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink};
    const gpu::InstanceFactory factory{logger};

    gpu::Instance instance = factory.create_instance({}).value();
    gpu::Device device = instance.create_device({}).value();
    gpu::CommandList commands = device.begin_commands().value();
    commands.dispatch(1); // no compute pipeline bound
    return 0;
}
