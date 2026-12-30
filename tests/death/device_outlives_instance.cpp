// Destroys an Instance while one of its Devices is alive (programmer error). CTest checks the report and the assert
// (see tests/CMakeLists.txt). Needs a GPU.

#include <bytee/gpu/instance_factory.hpp>

#include <optional>

namespace core = bytee::core;
namespace gpu = bytee::gpu;

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink};
    const gpu::InstanceFactory factory{logger};

    std::optional<gpu::Instance> instance = factory.create_instance({}).value();
    gpu::Device device = instance->create_device({.debug_name = "Leaky Device"}).value();
    instance.reset(); // wrong order: the device is still alive
    return 0;
}
