// Destroys a Device while one of its textures is alive (programmer error). CTest checks the report and the assert.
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
    std::optional<gpu::Device> device = instance.create_device({.debug_name = "Leaky Device"}).value();
    gpu::Texture texture = device
                               ->create_texture({.extent = {.width = 4, .height = 4},
                                                 .format = gpu::Format::RGBA8Unorm,
                                                 .usage = gpu::TextureUsage::Sampled,
                                                 .debug_name = "leaked"})
                               .value();
    device.reset(); // wrong order: the texture is still alive
    return 0;
}
