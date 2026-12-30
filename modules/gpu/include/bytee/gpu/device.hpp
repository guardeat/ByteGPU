#pragma once

#include <bytee/core/compiler.hpp>
#include <bytee/core/result.hpp>
#include <bytee/gpu/adapter.hpp>
#include <bytee/gpu/buffer.hpp>
#include <bytee/gpu/command_list.hpp>
#include <bytee/gpu/export.hpp>
#include <bytee/gpu/handles.hpp>
#include <bytee/gpu/pipeline.hpp>
#include <bytee/gpu/queue.hpp>
#include <bytee/gpu/sampler.hpp>
#include <bytee/gpu/swapchain.hpp>
#include <bytee/gpu/texture.hpp>
#include <bytee/gpu/timestamp.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

namespace bytee::gpu {

// Fixed capacities of a device's resource pools (architecture §4.3). Creating more fails with LimitExceeded.
// max_textures and max_samplers also size the bindless descriptor heap; if the GPU confirms fewer descriptors they are
// reduced to what it supports (Device::capacities() reports the effective values).
struct DeviceCapacities {
    uint32_t max_buffers = 1u << 16;
    uint32_t max_textures = 1u << 16;
    uint32_t max_samplers = 1u << 12;
    uint32_t max_graphics_pipelines = 1u << 12;
    uint32_t max_compute_pipelines = 1u << 10;
    uint32_t max_timestamp_sets = 1u << 8;
};

// Which part of a texture to read back and which states the texture is in before and after.
struct TextureDownloadDesc {
    TextureRegion region;                          // zero extent: the whole mip level
    ResourceState before = ResourceState::CopySrc; // the texture's current state
    ResourceState after = ResourceState::CopySrc;  // state after the download
};

// Where texture upload data goes and which states the texture is in before and after.
struct TextureUploadDesc {
    TextureRegion region;                            // zero extent: the whole mip level
    ResourceState before = ResourceState::Undefined; // Undefined discards the previous contents
    ResourceState after = ResourceState::ShaderRead;
};

struct DeviceDesc {
    // AdapterInfo::index of the GPU to use. Empty: the best supported adapter (discrete > integrated > virtual >
    // others, then the most device-local memory).
    std::optional<uint32_t> adapter_index;
    DeviceCapacities capacities;
    std::string_view debug_name = "Device";
};

// A logical GPU device: creates and owns GPU resources and queues. Created by Instance::create_device().
// Move-only. Must be destroyed before the Instance that created it.
class BYTEE_GPU_API Device {
private:
    detail::DeviceImpl* impl_ = nullptr;

public:
    Device() noexcept = default;
    ~Device();

    Device(Device&& other) noexcept
        : impl_(std::exchange(other.impl_, nullptr)) {}
    Device& operator=(Device&& other) noexcept;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] bool is_valid() const noexcept { return impl_ != nullptr; }
    [[nodiscard]] const AdapterInfo& adapter() const noexcept;
    // Effective capacities: max_textures / max_samplers may be lower than requested if the GPU's bindless heap is
    // smaller.
    [[nodiscard]] const DeviceCapacities& capacities() const noexcept;
    // What timestamps mean; none: the GPU cannot tell the time.
    [[nodiscard]] std::optional<TimestampClock> timestamp_clock() const noexcept;
    // True if swapchains can be created (the instance supports presentation and so does the adapter).
    [[nodiscard]] bool is_presentation_supported() const noexcept;

    // True once the GPU reported the device as lost. Lost is permanent: every fallible call then fails with
    // ErrorCode::DeviceLost without touching the GPU. Recover by destroying and recreating the device.
    [[nodiscard]] bool is_lost() const noexcept;

    // True if the GPU has finished all work up to and including `point` (non-blocking). False for points that were
    // never submitted and on a lost device (use wait() or is_lost() to tell these apart).
    [[nodiscard]] bool is_complete(SyncPoint point) const;

    // Blocks until `point` is complete, then releases retired GPU objects whose work has completed.
    // Errors: Timeout (allocation-free, so polling with short timeouts is cheap), InvalidArgument for a point that
    // was never submitted (it could never complete), DeviceLost.
    [[nodiscard]] core::Result<void> wait(SyncPoint point,
                                          std::chrono::nanoseconds timeout = std::chrono::nanoseconds::max());

    // Blocks until the GPU has finished all submitted work, then releases every retired GPU object.
    [[nodiscard]] core::Result<void> wait_idle();

    // Resources. Thread-safe. Errors: InvalidArgument (invalid description), NotSupported (e.g. a format/usage
    // combination the GPU lacks), LimitExceeded (pool full), OutOfMemory, DeviceLost. Destroying the returned
    // resource retires it: the GPU object lives until the GPU has finished all work that could use it.
    [[nodiscard]] core::Result<Buffer> create_buffer(const BufferDesc& desc);
    // Textures with Sampled / Storage usage are written into the bindless heap at bindless_index(texture). Sample them
    // in the ShaderRead or DepthRead state; access storage textures in ShaderWrite.
    [[nodiscard]] core::Result<Texture> create_texture(const TextureDesc& desc);
    [[nodiscard]] core::Result<Sampler> create_sampler(const SamplerDesc& desc);
    [[nodiscard]] core::Result<TimestampSet> create_timestamp_set(const TimestampSetDesc& desc);
    // Creating pipelines compiles shaders for the GPU: do it at load time, not per frame.
    [[nodiscard]] core::Result<GraphicsPipeline> create_graphics_pipeline(const GraphicsPipelineDesc& desc);
    [[nodiscard]] core::Result<ComputePipeline> create_compute_pipeline(const ComputePipelineDesc& desc);

    // Description of a live resource. The reference stays valid until the resource is destroyed.
    [[nodiscard]] const BufferInfo& info(BufferHandle buffer) const noexcept;
    [[nodiscard]] const TextureInfo& info(TextureHandle texture) const noexcept;

    // CPU access to Upload / Readback buffers (persistently mapped; flushes/invalidates as needed). The range must lie
    // inside the buffer.
    [[nodiscard]] core::Result<void> write(BufferHandle buffer, uint64_t offset, std::span<const std::byte> data);
    [[nodiscard]] core::Result<void> read(BufferHandle buffer, uint64_t offset, std::span<std::byte> data) const;

    // The first timestamps of a set; false: some are not written yet. Read them once the commands that reset and wrote
    // them have completed.
    [[nodiscard]] core::Result<bool> read_timestamps(TimestampSetHandle set, std::span<uint64_t> ticks) const;

    // Commands. Thread-safe. A command list's resources must stay alive until it is submitted.
    [[nodiscard]] core::Result<CommandList> begin_commands(QueueType queue = QueueType::Graphics);
    // The last work submitted to a queue; complete if there was none.
    [[nodiscard]] SyncPoint last_submission(QueueType queue = QueueType::Graphics) const noexcept;
    // Consumes the list; the returned SyncPoint completes when the GPU has executed it.
    [[nodiscard]] core::Result<SyncPoint> submit(CommandList&& commands);

    // Presentation. Errors: NotSupported (no presentation support, unsupported window platform in this build),
    // InvalidArgument, DeviceLost.
    [[nodiscard]] core::Result<Swapchain> create_swapchain(const SwapchainDesc& desc);
    // Submits `commands` (which must leave the acquired image in the Present state) and presents the image. Call it
    // once per acquire() that returned a valid frame (otherwise: InvalidArgument). The SyncPoint completes when the
    // commands have executed. An out-of-date swapchain is recreated at the next acquire.
    [[nodiscard]] core::Result<SyncPoint> present(Swapchain& swapchain, CommandList&& commands);

    // Upload helpers: copy CPU data into GPU-local resources through a staging buffer (freed automatically once the
    // copy has completed). The returned SyncPoint completes with the copy; later work on the same queue may use the
    // data without waiting. Errors: InvalidArgument (size mismatch), plus resource-creation errors.
    [[nodiscard]] core::Result<SyncPoint> upload(BufferHandle dst, uint64_t dst_offset,
                                                 std::span<const std::byte> data);
    [[nodiscard]] core::Result<SyncPoint> upload(TextureHandle dst, std::span<const std::byte> data,
                                                 const TextureUploadDesc& desc);

    // Reads a texture region back into `data` (tightly packed texels; its size must match the region). Blocks until
    // the GPU has finished all work submitted before it — for screenshots, tests and tools, not per-frame use.
    // The texture needs CopySrc usage.
    [[nodiscard]] core::Result<void> download(TextureHandle src, std::span<std::byte> data,
                                              const TextureDownloadDesc& desc);

private:
    friend class Instance;
    // Backend access to the implementation (defined by the backend).
    friend detail::DeviceImpl* get_impl(const Device& device) noexcept;

    explicit Device(detail::DeviceImpl* impl) noexcept
        : impl_(impl) {}
};

} // namespace bytee::gpu
