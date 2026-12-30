#pragma once

#include <cstdint>
#include <string_view>

namespace bytee::gpu {

// Places for times the GPU writes while it works: CommandList::write_timestamp(), then Device::read_timestamps().
struct TimestampSetDesc {
    uint32_t count = 0;
    std::string_view debug_name;
};

// How to read a timestamp: a clock of the GPU that counts in steps of its own.
struct TimestampClock {
    double nanoseconds_per_tick = 0.0;
    uint64_t mask = 0; // the bits that count: some clocks start over after a minute

    // From one timestamp to a later one.
    [[nodiscard]] constexpr double nanoseconds(uint64_t begin, uint64_t end) const noexcept {
        return static_cast<double>((end - begin) & mask) * nanoseconds_per_tick;
    }
};

} // namespace bytee::gpu
