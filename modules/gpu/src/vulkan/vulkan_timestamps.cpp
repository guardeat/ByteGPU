// Timestamp sets: query pools whose results the CPU reads. Copying them on the GPU would do for most drivers, but
// MoltenVK has them only once the whole command list has executed.

#include "vulkan/vulkan_device.hpp"

#include <bytee/core/assert.hpp>

namespace bytee::gpu {

void ResourceReleaser::operator()(TimestampSetHandle set) const noexcept {
    if (device_ != nullptr) {
        device_->release(set);
    }
}

void detail::DeviceImpl::release(TimestampSetHandle set) {
    retire_or_destroy(retired.timestamp_sets, set, [this](TimestampSetHandle handle) { destroy_now(handle); });
}

void detail::DeviceImpl::destroy_now(TimestampSetHandle set) {
    const std::scoped_lock lock{resources.mutex};
    vulkan::TimestampSetRecord& record = resources.timestamp_sets.get(set);
    vk.vkDestroyQueryPool(device, record.pool, nullptr);
    live_objects.remove(record.tracker_id);
    resources.timestamp_sets.remove(set);
}

core::Result<TimestampSet> Device::create_timestamp_set(const TimestampSetDesc& desc) {
    BYTEE_ASSERT(is_valid(), "Device is empty");
    detail::DeviceImpl& impl = *impl_;
    if (impl.lost.load(std::memory_order_acquire)) {
        return impl.lost_error();
    }
    const std::string_view name = desc.debug_name.empty() ? std::string_view{"(unnamed)"} : desc.debug_name;
    if (!impl.timestamp_clock) {
        return core::make_error(core::ErrorCode::NotSupported, "timestamp set '{}': this GPU has no clock", name);
    }
    if (desc.count == 0) {
        return core::make_error(core::ErrorCode::InvalidArgument, "timestamp set '{}': count is 0", name);
    }
    const VkQueryPoolCreateInfo info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                     .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                     .queryCount = desc.count};
    vulkan::TimestampSetRecord record{.count = desc.count, .debug_name = std::string{name}};
    if (const VkResult result = impl.vk.vkCreateQueryPool(impl.device, &info, nullptr, &record.pool);
        result != VK_SUCCESS) {
        return impl.fail(result, "vkCreateQueryPool");
    }
    vulkan::set_debug_name(impl.device, VK_OBJECT_TYPE_QUERY_POOL, record.pool, name);

    const VkQueryPool pool = record.pool;
    TimestampSetHandle handle;
    {
        const std::scoped_lock lock{impl.resources.mutex};
        record.tracker_id = impl.live_objects.add("TimestampSet", name);
        handle = impl.resources.timestamp_sets.insert(std::move(record)); // a full pool returns before consuming it
        if (!handle.is_valid()) {
            impl.live_objects.remove(record.tracker_id);
        }
    }
    if (!handle.is_valid()) {
        impl.vk.vkDestroyQueryPool(impl.device, pool, nullptr);
        return core::make_error(core::ErrorCode::LimitExceeded,
                                "timestamp set '{}': the device's capacity ({}) is reached", name,
                                impl.resources.timestamp_sets.capacity());
    }
    return TimestampSet{handle, ResourceReleaser{impl_}};
}

core::Result<bool> Device::read_timestamps(TimestampSetHandle set, std::span<uint64_t> ticks) const {
    BYTEE_ASSERT(is_valid(), "Device is empty");
    if (impl_->lost.load(std::memory_order_acquire)) {
        return impl_->lost_error();
    }
    const vulkan::TimestampSetRecord& record = impl_->resources.timestamp_sets.get(set);
    BYTEE_ASSERT(ticks.size() <= record.count, "read_timestamps: {} of set '{}', which has {}", ticks.size(),
                 record.debug_name, record.count);
    if (ticks.empty()) {
        return true;
    }
    const VkResult result =
        impl_->vk.vkGetQueryPoolResults(impl_->device, record.pool, 0, static_cast<uint32_t>(ticks.size()),
                                        ticks.size_bytes(), ticks.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result == VK_NOT_READY) {
        return false;
    }
    if (result != VK_SUCCESS) {
        return impl_->fail(result, "vkGetQueryPoolResults");
    }
    return true;
}

void CommandList::reset_timestamps(TimestampSetHandle set) {
    BYTEE_ASSERT(is_valid(), "CommandList is empty");
    BYTEE_ASSERT(!context_->in_render_pass, "not allowed inside a render pass");
    const vulkan::TimestampSetRecord& record = device_->resources.timestamp_sets.get(set);
    device_->vk.vkCmdResetQueryPool(context_->buffer, record.pool, 0, record.count);
}

void CommandList::write_timestamp(TimestampSetHandle set, uint32_t index) {
    BYTEE_ASSERT(is_valid(), "CommandList is empty");
    BYTEE_ASSERT(!context_->in_render_pass, "not allowed inside a render pass");
    const vulkan::TimestampSetRecord& record = device_->resources.timestamp_sets.get(set);
    BYTEE_ASSERT(index < record.count, "write_timestamp: index {} in set '{}', which has {}", index, record.debug_name,
                 record.count);
    device_->vk.vkCmdWriteTimestamp2(context_->buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, record.pool, index);
}

} // namespace bytee::gpu
