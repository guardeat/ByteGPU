#pragma once

#include "name_table.hpp"

#include <bytee/gpu/device.hpp>
#include <bytee/gpu/graph/graph_types.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace bytee::gpu::graph::detail {

// Measures how long the GPU works on each pass. The GPU is some frames behind, so results come late: they are picked up
// when they have arrived, never waited for.
class PassTimer {
private:
    // One frame's timestamps: the first before all passes, then one after each.
    struct Recording {
        gpu::TimestampSet timestamps;
        std::vector<NameTable::Name> passes;
        NameTable names;
        gpu::SyncPoint submission; // of the commands, or later ones; unknown until the next frame begins
        uint64_t last_tick = 0;    // of the frame it held before
        bool recorded = false;     // the GPU has yet to finish it, or its results are not picked up
    };
    static constexpr uint32_t k_max_passes = 255;
    static constexpr uint32_t k_recordings = 4; // more than frames are usually in flight

    std::array<Recording, k_recordings> recordings_;
    uint32_t next_ = 0;
    Recording* current_ = nullptr; // none: this frame is not timed
    std::vector<uint64_t> ticks_;  // scratch
    NameTable result_names_;
    std::vector<PassTime> results_;

public:
    // Picks up what has arrived. All commands recorded so far have been submitted.
    void begin_frame(gpu::Device& device);

    // Around the passes of a frame. A frame is skipped if the GPU has no clock, or is too far behind.
    [[nodiscard]] core::Result<void> begin(gpu::Device& device, gpu::CommandList& commands);
    void end_pass(gpu::CommandList& commands, std::string_view name); // times the first k_max_passes

    [[nodiscard]] std::span<const PassTime> results() const noexcept { return results_; }

private:
    void pick_up(const gpu::Device& device, Recording& recording, const gpu::TimestampClock& clock);
};

} // namespace bytee::gpu::graph::detail
