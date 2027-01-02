// Buffers and textures: creation, lookup, CPU access and deferred destruction.

#include "vulkan/vulkan_convert.hpp"
#include "vulkan/vulkan_device.hpp"

#include <bytee/core/assert.hpp>
#include <bytee/gpu/cube.hpp>

#include <array>
#include <cstring>
#include <format>
#include <string>
#include <vector>

namespace bytee::gpu {

namespace {

constexpr std::string_view k_unnamed = "(unnamed)";

std::string_view name_or_default(std::string_view name) noexcept {
    return name.empty() ? k_unnamed : name;
}

VmaAllocationCreateInfo allocation_info_for(MemoryLocation memory) noexcept {
    switch (memory) {
    case MemoryLocation::Device: return VmaAllocationCreateInfo{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    case MemoryLocation::Upload:
        return VmaAllocationCreateInfo{
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };
    case MemoryLocation::Readback:
        return VmaAllocationCreateInfo{
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO,
        };
    }
    return VmaAllocationCreateInfo{.usage = VMA_MEMORY_USAGE_AUTO};
}

core::Result<void> validate(const BufferDesc& desc) {
    if (desc.size == 0) {
        return core::make_error(core::ErrorCode::InvalidArgument, "buffer '{}': size must not be 0",
                                name_or_default(desc.debug_name));
    }
    if (desc.usage.none()) {
        return core::make_error(core::ErrorCode::InvalidArgument, "buffer '{}': usage must not be empty",
                                name_or_default(desc.debug_name));
    }
    return {};
}

core::Result<void> validate_sample_count(const TextureDesc& desc, std::string_view name) {
    if (desc.sample_count == 1) {
        return {};
    }
    if (!vulkan::to_vk_sample_count(desc.sample_count)) {
        return core::make_error(core::ErrorCode::InvalidArgument, "texture '{}': {} samples, not 1, 2, 4 or 8", name,
                                desc.sample_count);
    }
    if (desc.dimension != TextureDimension::Texture2D || desc.mip_levels != 1 || desc.array_layers != 1) {
        return core::make_error(core::ErrorCode::InvalidArgument,
                                "texture '{}': multisampled textures are 2D with one mip level and one layer", name);
    }
    constexpr core::Flags<TextureUsage> k_attachments =
        TextureUsage::ColorAttachment | TextureUsage::DepthStencilAttachment;
    if (!desc.usage.has_any(k_attachments) ||
        desc.usage.has_any(TextureUsage::Storage | TextureUsage::CopySrc | TextureUsage::CopyDst)) {
        return core::make_error(core::ErrorCode::InvalidArgument,
                                "texture '{}': multisampled textures are attachments, at most sampled besides", name);
    }
    return {};
}

core::Result<void> validate(const TextureDesc& desc, const VkPhysicalDeviceLimits& limits) {
    const std::string_view name = name_or_default(desc.debug_name);
    const core::Extent3D& extent = desc.extent;
    if (desc.format == Format::Undefined) {
        return core::make_error(core::ErrorCode::InvalidArgument, "texture '{}': format must not be Undefined", name);
    }
    if (desc.usage.none()) {
        return core::make_error(core::ErrorCode::InvalidArgument, "texture '{}': usage must not be empty", name);
    }
    if (extent.width == 0 || extent.height == 0 || extent.depth == 0 || desc.mip_levels == 0 ||
        desc.array_layers == 0) {
        return core::make_error(core::ErrorCode::InvalidArgument,
                                "texture '{}': extent ({}x{}x{}), mip levels and array layers must not be 0", name,
                                extent.width, extent.height, extent.depth);
    }
    if (desc.dimension == TextureDimension::Texture2D) {
        if (extent.depth != 1) {
            return core::make_error(core::ErrorCode::InvalidArgument, "texture '{}': 2D textures need depth 1", name);
        }
        if (extent.width > limits.maxImageDimension2D || extent.height > limits.maxImageDimension2D ||
            desc.array_layers > limits.maxImageArrayLayers) {
            return core::make_error(
                core::ErrorCode::InvalidArgument,
                "texture '{}': {}x{} with {} layers exceeds the device limits ({} pixels, {} layers)", name,
                extent.width, extent.height, desc.array_layers, limits.maxImageDimension2D, limits.maxImageArrayLayers);
        }
    } else if (desc.dimension == TextureDimension::TextureCube) {
        if (extent.width != extent.height || extent.depth != 1 || desc.array_layers != k_cube_face_count) {
            return core::make_error(core::ErrorCode::InvalidArgument,
                                    "texture '{}': cube textures are square with {} layers, not {}x{}x{} with {}", name,
                                    k_cube_face_count, extent.width, extent.height, extent.depth, desc.array_layers);
        }
        if (extent.width > limits.maxImageDimensionCube) {
            return core::make_error(core::ErrorCode::InvalidArgument,
                                    "texture '{}': cube faces of {} pixels exceed the device limit of {}", name,
                                    extent.width, limits.maxImageDimensionCube);
        }
        if (desc.usage.has(TextureUsage::Storage)) {
            return core::make_error(core::ErrorCode::InvalidArgument,
                                    "texture '{}': cube textures cannot be storage textures", name);
        }
    } else {
        if (desc.array_layers != 1) {
            return core::make_error(core::ErrorCode::InvalidArgument, "texture '{}': 3D textures have one layer", name);
        }
        if (extent.width > limits.maxImageDimension3D || extent.height > limits.maxImageDimension3D ||
            extent.depth > limits.maxImageDimension3D) {
            return core::make_error(core::ErrorCode::InvalidArgument,
                                    "texture '{}': {}x{}x{} exceeds the device limit of {}", name, extent.width,
                                    extent.height, extent.depth, limits.maxImageDimension3D);
        }
        if (is_depth_format(desc.format)) {
            return core::make_error(core::ErrorCode::InvalidArgument, "texture '{}': 3D textures cannot use depth",
                                    name);
        }
        if (desc.usage.has(TextureUsage::ColorAttachment)) { // Vulkan needs a special image for 2D views of its slices
            return core::make_error(core::ErrorCode::InvalidArgument, "texture '{}': 3D textures cannot be attachments",
                                    name);
        }
    }
    BYTEE_TRY(validate_sample_count(desc, name));
    if (desc.mip_levels > full_mip_count(extent)) {
        return core::make_error(core::ErrorCode::InvalidArgument, "texture '{}': {} mip levels, at most {} possible",
                                name, desc.mip_levels, full_mip_count(extent));
    }
    if (desc.usage.has(TextureUsage::DepthStencilAttachment) && !is_depth_format(desc.format)) {
        return core::make_error(core::ErrorCode::InvalidArgument,
                                "texture '{}': depth-stencil attachments need a depth format", name);
    }
    if (desc.usage.has(TextureUsage::ColorAttachment) && is_depth_format(desc.format)) {
        return core::make_error(core::ErrorCode::InvalidArgument,
                                "texture '{}': color attachments cannot use a depth format", name);
    }
    return {};
}

// Fills record.attachment_views, in the order TextureRecord::attachment_view() expects. On failure the views made so
// far stay in the record.
VkResult create_attachment_views(detail::DeviceImpl& impl, const TextureDesc& desc, std::string_view name,
                                 vulkan::TextureRecord& record) {
    record.attachment_views.reserve(std::size_t{desc.array_layers} * desc.mip_levels);
    for (uint32_t layer = 0; layer < desc.array_layers; ++layer) {
        for (uint32_t mip = 0; mip < desc.mip_levels; ++mip) {
            const VkImageViewCreateInfo view_info{
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = record.image,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = vulkan::to_vk_format(desc.format),
                .subresourceRange = {.aspectMask = has_stencil(desc.format)
                                                       ? VkImageAspectFlags{VK_IMAGE_ASPECT_DEPTH_BIT |
                                                                            VK_IMAGE_ASPECT_STENCIL_BIT}
                                                       : vulkan::aspect_mask(desc.format),
                                     .baseMipLevel = mip,
                                     .levelCount = 1,
                                     .baseArrayLayer = layer,
                                     .layerCount = 1},
            };
            VkImageView view = VK_NULL_HANDLE;
            if (const VkResult result = impl.vk.vkCreateImageView(impl.device, &view_info, nullptr, &view);
                result != VK_SUCCESS) {
                return result;
            }
            record.attachment_views.push_back(view);
            vulkan::set_debug_name(impl.device, VK_OBJECT_TYPE_IMAGE_VIEW, view,
                                   std::format("{} attachment view (mip {}, layer {})", name, mip, layer));
        }
    }
    return VK_SUCCESS;
}

void destroy_views(const detail::DeviceImpl& impl, const vulkan::TextureRecord& record) {
    for (const VkImageView view : record.attachment_views) {
        if (view != record.view) { // a swapchain image uses one view for both
            impl.vk.vkDestroyImageView(impl.device, view, nullptr);
        }
    }
    impl.vk.vkDestroyImageView(impl.device, record.view, nullptr);
}

} // namespace

// ----------------------------------------------------------------------------------------------------------------
// Releaser (public deleter of Buffer / Texture)

void ResourceReleaser::operator()(BufferHandle buffer) const noexcept {
    if (device_ != nullptr) {
        device_->release(buffer);
    }
}

void ResourceReleaser::operator()(TextureHandle texture) const noexcept {
    if (device_ != nullptr) {
        device_->release(texture);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Deferred destruction

void detail::DeviceImpl::release(BufferHandle buffer) {
    retire_or_destroy(retired.buffers, buffer, [this](BufferHandle handle) { destroy_now(handle); });
}

void detail::DeviceImpl::release(TextureHandle texture) {
    retire_or_destroy(retired.textures, texture, [this](TextureHandle handle) { destroy_now(handle); });
}

void detail::DeviceImpl::write_bindless(TextureHandle texture, const vulkan::TextureRecord& record) {
    std::array<VkDescriptorImageInfo, 2> images{};
    std::array<VkWriteDescriptorSet, 2> writes{};
    uint32_t count = 0;
    const auto add = [&](vulkan::BindlessSet set, VkDescriptorType type, VkImageLayout layout) {
        images[count] = VkDescriptorImageInfo{.imageView = record.view, .imageLayout = layout};
        writes[count] = VkWriteDescriptorSet{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                             .dstSet = bindless.sets[static_cast<std::size_t>(set)],
                                             .dstBinding = 0,
                                             .dstArrayElement = texture.index(),
                                             .descriptorCount = 1,
                                             .descriptorType = type,
                                             .pImageInfo = &images[count]};
        ++count;
    };
    if (record.info.usage.has(TextureUsage::Sampled)) {
        add(vulkan::BindlessSet::SampledTextures, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL);
    }
    if (record.info.usage.has(TextureUsage::Storage)) {
        add(vulkan::BindlessSet::StorageTextures, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_IMAGE_LAYOUT_GENERAL);
    }
    if (count > 0) {
        const std::scoped_lock lock{bindless.mutex};
        vk.vkUpdateDescriptorSets(device, count, writes.data(), 0, nullptr);
    }
}

void detail::DeviceImpl::free_memory(VkBuffer buffer, VmaAllocation allocation) const noexcept {
    const std::scoped_lock lock{memory_mutex};
    vmaDestroyBuffer(allocator, buffer, allocation);
}

void detail::DeviceImpl::free_memory(VkImage image, VmaAllocation allocation) const noexcept {
    const std::scoped_lock lock{memory_mutex};
    vmaDestroyImage(allocator, image, allocation);
}

void detail::DeviceImpl::destroy_now(BufferHandle buffer) {
    const std::scoped_lock lock{resources.mutex};
    vulkan::BufferRecord& record = resources.buffers.get(buffer);
    free_memory(record.buffer, record.allocation);
    live_objects.remove(record.tracker_id);
    resources.buffers.remove(buffer);
}

void detail::DeviceImpl::destroy_now(TextureHandle texture) {
    const std::scoped_lock lock{resources.mutex};
    vulkan::TextureRecord& record = resources.textures.get(texture);
    destroy_views(*this, record);
    if (!record.external) {
        free_memory(record.image, record.allocation);
    }
    live_objects.remove(record.tracker_id);
    resources.textures.remove(texture);
}

// ----------------------------------------------------------------------------------------------------------------
// Buffers

core::Result<Buffer> Device::create_buffer(const BufferDesc& desc) {
    BYTEE_ASSERT(is_valid(), "Device is empty");
    detail::DeviceImpl& impl = *impl_;
    if (impl.lost.load(std::memory_order_acquire)) {
        return impl.lost_error();
    }
    BYTEE_TRY(validate(desc));
    const std::string_view name = name_or_default(desc.debug_name);

    const VkBufferCreateInfo buffer_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = desc.size,
        .usage = vulkan::to_vk_buffer_usage(desc.usage),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    const VmaAllocationCreateInfo allocation_create_info = allocation_info_for(desc.memory);

    vulkan::BufferRecord record;
    VmaAllocationInfo allocation_info{};
    if (const VkResult result = vmaCreateBuffer(impl.allocator, &buffer_info, &allocation_create_info, &record.buffer,
                                                &record.allocation, &allocation_info);
        result != VK_SUCCESS) {
        return impl.fail(result, "vmaCreateBuffer");
    }
    record.mapped = static_cast<std::byte*>(allocation_info.pMappedData);

    const VkBufferDeviceAddressInfo address_info{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                                                 .buffer = record.buffer};
    record.info = BufferInfo{
        .size = desc.size,
        .usage = desc.usage,
        .memory = desc.memory,
        .device_address = impl.vk.vkGetBufferDeviceAddress(impl.device, &address_info),
        .debug_name = std::string{name},
    };
    vulkan::set_debug_name(impl.device, VK_OBJECT_TYPE_BUFFER, record.buffer, name);

    BufferHandle handle;
    {
        const std::scoped_lock lock{impl.resources.mutex};
        record.tracker_id = impl.live_objects.add("Buffer", name);
        handle = impl.resources.buffers.insert(std::move(record)); // a full pool returns before consuming `record`
        if (!handle.is_valid()) {
            impl.live_objects.remove(record.tracker_id);
        }
    }
    if (!handle.is_valid()) {
        impl.free_memory(record.buffer, record.allocation);
        return core::make_error(core::ErrorCode::LimitExceeded,
                                "buffer '{}': the device's buffer capacity ({}) is reached", name,
                                impl.resources.buffers.capacity());
    }
    return Buffer{handle, ResourceReleaser{impl_}};
}

const BufferInfo& Device::info(BufferHandle buffer) const noexcept {
    BYTEE_ASSERT(is_valid(), "Device is empty");
    return impl_->resources.buffers.get(buffer).info;
}

core::Result<void> Device::write(BufferHandle buffer, uint64_t offset, std::span<const std::byte> data) {
    BYTEE_ASSERT(is_valid(), "Device is empty");
    const vulkan::BufferRecord& record = impl_->resources.buffers.get(buffer);
    BYTEE_ASSERT(record.mapped != nullptr, "buffer '{}' is not CPU-accessible (memory: {})", record.info.debug_name,
                 to_string(record.info.memory));
    BYTEE_ASSERT(offset <= record.info.size && data.size() <= record.info.size - offset,
                 "write of {} bytes at offset {} exceeds buffer '{}' ({} bytes)", data.size(), offset,
                 record.info.debug_name, record.info.size);
    if (data.empty()) {
        return {};
    }
    std::memcpy(record.mapped + offset, data.data(), data.size());
    if (const VkResult result = vmaFlushAllocation(impl_->allocator, record.allocation, offset, data.size());
        result != VK_SUCCESS) {
        return impl_->fail(result, "vmaFlushAllocation");
    }
    return {};
}

core::Result<void> Device::read(BufferHandle buffer, uint64_t offset, std::span<std::byte> data) const {
    BYTEE_ASSERT(is_valid(), "Device is empty");
    const vulkan::BufferRecord& record = impl_->resources.buffers.get(buffer);
    BYTEE_ASSERT(record.mapped != nullptr, "buffer '{}' is not CPU-accessible (memory: {})", record.info.debug_name,
                 to_string(record.info.memory));
    BYTEE_ASSERT(offset <= record.info.size && data.size() <= record.info.size - offset,
                 "read of {} bytes at offset {} exceeds buffer '{}' ({} bytes)", data.size(), offset,
                 record.info.debug_name, record.info.size);
    if (data.empty()) {
        return {};
    }
    if (const VkResult result = vmaInvalidateAllocation(impl_->allocator, record.allocation, offset, data.size());
        result != VK_SUCCESS) {
        return impl_->fail(result, "vmaInvalidateAllocation");
    }
    std::memcpy(data.data(), record.mapped + offset, data.size());
    return {};
}

// ----------------------------------------------------------------------------------------------------------------
// Textures

core::Result<Texture> Device::create_texture(const TextureDesc& desc) {
    BYTEE_ASSERT(is_valid(), "Device is empty");
    detail::DeviceImpl& impl = *impl_;
    if (impl.lost.load(std::memory_order_acquire)) {
        return impl.lost_error();
    }
    BYTEE_TRY(validate(desc, impl.device_limits));
    const std::string_view name = name_or_default(desc.debug_name);
    const VkFormat format = vulkan::to_vk_format(desc.format);

    VkFormatProperties format_properties{};
    vkGetPhysicalDeviceFormatProperties(impl.physical_device, format, &format_properties);
    const VkFormatFeatureFlags required = vulkan::required_format_features(desc.usage);
    if ((format_properties.optimalTilingFeatures & required) != required) {
        return core::make_error(core::ErrorCode::NotSupported,
                                "texture '{}': format {} does not support the requested usage on this GPU", name,
                                to_string(desc.format));
    }

    const bool is_3d = desc.dimension == TextureDimension::Texture3D;
    const bool is_cube = desc.dimension == TextureDimension::TextureCube;
    // Not 3D: MoltenVK blits 3D textures without filtering over depth.
    constexpr VkFormatFeatureFlags k_mip_generation = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT |
                                                      VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    const bool can_generate_mips = !is_3d && desc.sample_count == 1 && desc.usage.has(TextureUsage::CopyDst) &&
                                   !is_depth_format(desc.format) &&
                                   (format_properties.optimalTilingFeatures & k_mip_generation) == k_mip_generation;
    VkImageUsageFlags usage = vulkan::to_vk_image_usage(desc.usage);
    if (can_generate_mips && desc.mip_levels > 1) {
        usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT; // generate_mips() reads each level to fill the next
    }

    const VkSampleCountFlagBits samples = *vulkan::to_vk_sample_count(desc.sample_count); // valid: checked above
    if (desc.sample_count > 1) {
        VkImageFormatProperties limits{};
        const VkResult result = vkGetPhysicalDeviceImageFormatProperties(impl.physical_device, format, VK_IMAGE_TYPE_2D,
                                                                         VK_IMAGE_TILING_OPTIMAL, usage, 0, &limits);
        if (result != VK_SUCCESS || (limits.sampleCounts & static_cast<VkSampleCountFlags>(samples)) == 0) {
            return core::make_error(core::ErrorCode::NotSupported,
                                    "texture '{}': this GPU cannot use format {} with {} samples", name,
                                    to_string(desc.format), desc.sample_count);
        }
    }

    const VkImageCreateInfo image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = is_cube ? VkImageCreateFlags{VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT} : VkImageCreateFlags{0},
        .imageType = is_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {.width = desc.extent.width, .height = desc.extent.height, .depth = desc.extent.depth},
        .mipLevels = desc.mip_levels,
        .arrayLayers = desc.array_layers,
        .samples = samples,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VmaAllocationCreateInfo allocation_create_info{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};

    vulkan::TextureRecord record;
    if (const VkResult result = vmaCreateImage(impl.allocator, &image_info, &allocation_create_info, &record.image,
                                               &record.allocation, nullptr);
        result != VK_SUCCESS) {
        return impl.fail(result, "vmaCreateImage");
    }

    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = record.image,
        .viewType = is_3d                   ? VK_IMAGE_VIEW_TYPE_3D
                    : is_cube               ? VK_IMAGE_VIEW_TYPE_CUBE
                    : desc.array_layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                            : VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange = {.aspectMask = vulkan::aspect_mask(desc.format),
                             .baseMipLevel = 0,
                             .levelCount = desc.mip_levels,
                             .baseArrayLayer = 0,
                             .layerCount = desc.array_layers},
    };
    // Views exist only for usages that read or write through one; transfer-only textures must not have a view.
    constexpr core::Flags<TextureUsage> k_view_usages = TextureUsage::Sampled | TextureUsage::Storage |
                                                        TextureUsage::ColorAttachment |
                                                        TextureUsage::DepthStencilAttachment;
    if (desc.usage.has_any(k_view_usages)) {
        if (const VkResult result = impl.vk.vkCreateImageView(impl.device, &view_info, nullptr, &record.view);
            result != VK_SUCCESS) {
            impl.free_memory(record.image, record.allocation);
            return impl.fail(result, "vkCreateImageView");
        }
        vulkan::set_debug_name(impl.device, VK_OBJECT_TYPE_IMAGE_VIEW, record.view, std::format("{} view", name));
    }

    if (desc.usage.has_any(TextureUsage::ColorAttachment | TextureUsage::DepthStencilAttachment)) {
        if (const VkResult result = create_attachment_views(impl, desc, name, record); result != VK_SUCCESS) {
            destroy_views(impl, record);
            impl.free_memory(record.image, record.allocation);
            return impl.fail(result, "vkCreateImageView (attachment)");
        }
    }

    record.info = TextureInfo{
        .dimension = desc.dimension,
        .extent = desc.extent,
        .mip_levels = desc.mip_levels,
        .array_layers = desc.array_layers,
        .sample_count = desc.sample_count,
        .format = desc.format,
        .usage = desc.usage,
        .can_generate_mips = can_generate_mips,
        .debug_name = std::string{name},
    };
    vulkan::set_debug_name(impl.device, VK_OBJECT_TYPE_IMAGE, record.image, name);

    TextureHandle handle;
    {
        const std::scoped_lock lock{impl.resources.mutex};
        record.tracker_id = impl.live_objects.add("Texture", name);
        handle = impl.resources.textures.insert(std::move(record)); // a full pool returns before consuming `record`
        if (!handle.is_valid()) {
            impl.live_objects.remove(record.tracker_id);
        }
    }
    if (handle.is_valid()) {
        impl.write_bindless(handle, impl.resources.textures.get(handle));
    } else {
        destroy_views(impl, record);
        impl.free_memory(record.image, record.allocation);
        return core::make_error(core::ErrorCode::LimitExceeded,
                                "texture '{}': the device's texture capacity ({}) is reached", name,
                                impl.resources.textures.capacity());
    }
    return Texture{handle, ResourceReleaser{impl_}};
}

const TextureInfo& Device::info(TextureHandle texture) const noexcept {
    BYTEE_ASSERT(is_valid(), "Device is empty");
    return impl_->resources.textures.get(texture).info;
}

} // namespace bytee::gpu
