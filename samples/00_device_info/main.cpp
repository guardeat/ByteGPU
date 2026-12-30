// Lists the GPUs ByteGPU can see, whether each one meets ByteGPU's requirements, and creates a device on the best
// one.

#include <bytee/core/log.hpp>
#include <bytee/core/version.hpp>
#include <bytee/gpu/backend.hpp>
#include <bytee/gpu/instance_factory.hpp>

namespace core = bytee::core;
namespace gpu = bytee::gpu;

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink, core::LogLevel::Info};

    logger.info("ByteGPU {} | RHI backend: {}", core::version_string(), gpu::backend_name());

    const gpu::InstanceFactory factory{logger};
    core::Result<gpu::Instance> instance = factory.create_instance({
        .app_name = "00_device_info",
        .app_version = {.major = 0, .minor = 1, .patch = 0},
        .enable_validation = true,
    });
    if (!instance) {
        logger.error("cannot create an instance: {}", instance.error().message());
        return 1;
    }

    for (const gpu::AdapterInfo& adapter : instance->adapters()) {
        logger.info("adapter {}: {} | {} | {} {} | API {}.{}.{} | {} MiB device-local | {}", adapter.index,
                    adapter.name, gpu::to_string(adapter.type), adapter.driver_name, adapter.driver_info,
                    adapter.api_version.major, adapter.api_version.minor, adapter.api_version.patch,
                    adapter.device_local_memory_bytes / (1024 * 1024),
                    adapter.is_supported ? "supported" : "unsupported: " + adapter.unsupported_reason);
    }

    core::Result<gpu::Device> device = instance->create_device({.debug_name = "Main Device"});
    if (!device) {
        logger.error("cannot create a device: {}", device.error().message());
        return 1;
    }
    logger.info("device created on {} (presentation: {}, bindless capacity: {} textures, {} samplers)",
                device->adapter().name, device->is_presentation_supported() ? "yes" : "no",
                device->capacities().max_textures, device->capacities().max_samplers);

    // Resources are RAII owners; they are retired (destroyed once the GPU is done) when they go out of scope.
    core::Result<gpu::Buffer> buffer = device->create_buffer({
        .size = 64 * 1024,
        .usage = gpu::BufferUsage::Storage | gpu::BufferUsage::CopyDst,
        .debug_name = "example buffer",
    });
    core::Result<gpu::Texture> texture = device->create_texture({
        .extent = {.width = 1024, .height = 1024},
        .mip_levels = gpu::full_mip_count({.width = 1024, .height = 1024}),
        .format = gpu::Format::RGBA8Srgb,
        .usage = gpu::TextureUsage::Sampled | gpu::TextureUsage::CopyDst,
        .debug_name = "example texture",
    });
    if (!buffer || !texture) {
        logger.error("cannot create resources: {}", !buffer ? buffer.error().message() : texture.error().message());
        return 1;
    }
    const gpu::BufferInfo& buffer_info = device->info(*buffer);
    const gpu::TextureInfo& texture_info = device->info(*texture);
    logger.info("buffer '{}': {} KiB, GPU address 0x{:x}", buffer_info.debug_name, buffer_info.size / 1024,
                buffer_info.device_address);
    logger.info("texture '{}': {}x{} {} with {} mip levels", texture_info.debug_name, texture_info.extent.width,
                texture_info.extent.height, gpu::to_string(texture_info.format), texture_info.mip_levels);
    return 0;
}
