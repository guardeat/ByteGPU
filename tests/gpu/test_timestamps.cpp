// The GPU's clock: timestamps in command lists, and the times of a graph's passes.

#include "support/error_text.hpp"
#include "support/gpu_fixture.hpp"

#include <bytee/gpu/graph/render_graph.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace gpu = bytee::gpu;
using bytee::tests::DeviceFixture;
using bytee::tests::error_text;

namespace {

constexpr uint64_t k_work_size = 16u << 20u;

struct TimestampFixture : DeviceFixture {
    gpu::Buffer work =
        device.create_buffer({.size = k_work_size, .usage = gpu::BufferUsage::CopyDst, .debug_name = "work"}).value();
};

// Fills a buffer `repeats` times.
struct FillPass {
    gpu::graph::BufferRef target;
    int repeats = 1;

    void setup(gpu::graph::PassBuilder& builder) { builder.write(target, gpu::ResourceState::CopyDst); }
    void execute(gpu::graph::PassContext& context) {
        for (int i = 0; i < repeats; ++i) {
            context.commands().fill_buffer(context.buffer(target), 0, k_work_size, static_cast<uint32_t>(i));
        }
    }
};

} // namespace

TEST_CASE("Timestamps from before and after a clock starts over") {
    constexpr gpu::TimestampClock clock{.nanoseconds_per_tick = 2.0, .mask = 0xFF};
    static_assert(clock.nanoseconds(10, 15) == 10.0);
    static_assert(clock.nanoseconds(0xFE, 0x01) == 6.0);
}

TEST_CASE_FIXTURE(TimestampFixture, "Timestamps follow each other") {
    const std::optional<gpu::TimestampClock> clock = device.timestamp_clock();
    if (!clock) {
        return; // this GPU cannot tell the time
    }
    CHECK(clock->nanoseconds_per_tick > 0.0);
    constexpr uint32_t k_count = 32;
    const gpu::TimestampSet times = device.create_timestamp_set({.count = k_count, .debug_name = "times"}).value();
    uint64_t end_of_last_run = 0;
    for (int run = 0; run < 3; ++run) { // the set is used again: its times must be new
        gpu::CommandList commands = device.begin_commands().value();
        commands.reset_timestamps(times);
        commands.write_timestamp(times, 0);
        for (uint32_t i = 1; i < k_count; ++i) {
            commands.fill_buffer(work, 0, k_work_size, i);
            commands.write_timestamp(times, i);
        }
        REQUIRE(device.submit(std::move(commands)).has_value());
        REQUIRE(device.wait_idle().has_value());

        std::array<uint64_t, k_count> ticks{};
        const auto read = device.read_timestamps(times, ticks);
        REQUIRE_MESSAGE(read.has_value(), error_text(read));
        CHECK(*read);
        CHECK(ticks.front() > end_of_last_run);
        CHECK(std::ranges::is_sorted(ticks));
        CHECK(ticks.back() > ticks.front());
        CHECK(clock->nanoseconds(ticks.front(), ticks.back()) < 1.0e10);
        end_of_last_run = ticks.back();
    }
}

TEST_CASE_FIXTURE(TimestampFixture, "Timestamp sets need places") {
    const auto created = device.create_timestamp_set({});
    REQUIRE_FALSE(created.has_value());
    CHECK(created.error().code() ==
          (device.timestamp_clock() ? bytee::core::ErrorCode::InvalidArgument : bytee::core::ErrorCode::NotSupported));
}

TEST_CASE_FIXTURE(TimestampFixture, "A graph measures its passes") {
    gpu::graph::RenderGraph graph{device};
    FillPass little{.target = {}, .repeats = 1};
    FillPass much{.target = {}, .repeats = 40};
    const auto draw_frame = [&] {
        graph.reset();
        little.target = graph.import_buffer(
            "work", work, {.before = gpu::ResourceState::CopyDst, .after = gpu::ResourceState::CopyDst});
        much.target = little.target;
        graph.add_pass("little", little);
        graph.add_pass("much", much);
        const auto done = graph.execute();
        REQUIRE_MESSAGE(done.has_value(), error_text(done));
    };
    draw_frame();
    REQUIRE(device.wait_idle().has_value());
    graph.reset();
    CHECK(graph.pass_times().empty()); // off by default

    graph.set_timing(true);
    draw_frame();
    CHECK(graph.pass_times().empty()); // nothing has arrived
    REQUIRE(device.wait_idle().has_value());
    graph.reset();
    if (!device.timestamp_clock()) {
        CHECK(graph.pass_times().empty());
        return;
    }
    REQUIRE(graph.pass_times().size() == 2);
    CHECK(graph.pass_times()[0].name == "little");
    CHECK(graph.pass_times()[1].name == "much");
    CHECK(graph.pass_times()[1].milliseconds > 0.0);
    CHECK(graph.pass_times()[1].milliseconds < 10'000.0);
    CHECK(graph.pass_times()[1].milliseconds > graph.pass_times()[0].milliseconds);

    for (int i = 0; i < 20; ++i) { // far ahead of the GPU: frames are skipped, never waited for
        draw_frame();
    }
    REQUIRE(device.wait_idle().has_value());
    graph.set_timing(false);
    graph.reset();
    CHECK(graph.pass_times().size() == 2);
}

TEST_CASE_FIXTURE(TimestampFixture, "Commands that are never submitted leave no times") {
    gpu::graph::RenderGraph graph{device};
    graph.set_timing(true);
    FillPass pass;
    const auto add_pass = [&](std::string_view name) {
        graph.reset();
        pass.target = graph.import_buffer(
            "work", work, {.before = gpu::ResourceState::CopyDst, .after = gpu::ResourceState::CopyDst});
        graph.add_pass(name, pass);
    };
    for (int i = 0; i < 4; ++i) { // all recordings have held something
        add_pass("submitted");
        REQUIRE(graph.execute().has_value());
        REQUIRE(device.wait_idle().has_value());
    }
    add_pass("discarded");
    REQUIRE(graph.record().has_value());
    graph.reset();
    if (device.timestamp_clock()) {
        REQUIRE(graph.pass_times().size() == 1);
        CHECK(graph.pass_times()[0].name == "submitted");
    }
}
