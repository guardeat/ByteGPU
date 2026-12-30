#include <bytee/gpu/backend.hpp>

namespace bytee::gpu {

BackendType backend_type() noexcept {
    return BackendType::Vulkan;
}

std::string_view backend_name() noexcept {
    return "Vulkan";
}

} // namespace bytee::gpu
