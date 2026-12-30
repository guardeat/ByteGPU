#pragma once

#include <bytee/gpu/export.hpp>

#include <cstdint>
#include <string_view>

namespace bytee::gpu {

enum class BackendType : uint8_t {
    Vulkan,
};

// The backend compiled into this build (BYTEE_GPU_BACKEND).
[[nodiscard]] BYTEE_GPU_API BackendType backend_type() noexcept;
[[nodiscard]] BYTEE_GPU_API std::string_view backend_name() noexcept;

} // namespace bytee::gpu
