#include "pass_timer.hpp"

#include <optional>
#include <utility>

namespace bytee::gpu::graph::detail {

void PassTimer::begin_frame(gpu::Device& device) {
    const std::optional<gpu::TimestampClock> clock = device.timestamp_clock();
    if (!clock) {
        return;
    }
    if (current_ != nullptr) {
        current_->submission = device.last_submission();
        current_ = nullptr;
    }
    for (uint32_t i = 0; i < k_recordings; ++i) { // from the oldest on: the newest results stay
        Recording& recording = recordings_[(next_ + i) % k_recordings];
        if (recording.recorded && device.is_complete(recording.submission)) {
            pick_up(device, recording, *clock);
            recording.recorded = false;
        }
    }
}

core::Result<void> PassTimer::begin(gpu::Device& device, gpu::CommandList& commands) {
    Recording& recording = recordings_[next_];
    if (!device.timestamp_clock() || recording.recorded) {
        return {};
    }
    if (!recording.timestamps.is_valid()) {
        core::Result<gpu::TimestampSet> timestamps =
            device.create_timestamp_set({.count = k_max_passes + 1, .debug_name = "pass times"});
        if (!timestamps) {
            return std::move(timestamps).error();
        }
        recording.timestamps = std::move(*timestamps);
    }
    next_ = (next_ + 1) % k_recordings;
    current_ = &recording;
    recording.recorded = true;
    recording.passes.clear();
    recording.names.clear();
    commands.reset_timestamps(recording.timestamps);
    commands.write_timestamp(recording.timestamps, 0);
    return {};
}

void PassTimer::end_pass(gpu::CommandList& commands, std::string_view name) {
    if (current_ == nullptr || current_->passes.size() == k_max_passes) {
        return;
    }
    current_->passes.push_back(current_->names.add(name));
    commands.write_timestamp(current_->timestamps, static_cast<uint32_t>(current_->passes.size()));
}

void PassTimer::pick_up(const gpu::Device& device, Recording& recording, const gpu::TimestampClock& clock) {
    ticks_.resize(recording.passes.size() + 1);
    const core::Result<bool> read = device.read_timestamps(recording.timestamps, ticks_);
    if (!read || !*read) {
        return; // a lost device: whatever is done next reports it
    }
    if (ticks_.back() == recording.last_tick) {
        return; // the commands were never submitted: these are the times of an earlier frame
    }
    recording.last_tick = ticks_.back();
    results_.clear();
    std::swap(result_names_, recording.names); // the results' names stay while the recording is used again
    for (std::size_t i = 0; i < recording.passes.size(); ++i) {
        results_.push_back({.name = result_names_.get(recording.passes[i]),
                            .milliseconds = clock.nanoseconds(ticks_[i], ticks_[i + 1]) * 1.0e-6});
    }
}

} // namespace bytee::gpu::graph::detail
