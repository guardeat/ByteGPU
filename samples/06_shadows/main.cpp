// Cascaded shadow maps: walk through a field of boxes with WASD and the mouse, change the sun and the cascades in the
// panel (Esc releases the mouse).
//   06_shadows [--frames N]              (exit after N frames, e.g. for automated runs)
//   06_shadows --screenshot out.ppm      (render one image without a window)

#include "fps_camera.hpp"
#include "fps_controls.hpp"
#include "frame_limit.hpp"
#include "imgui_pass.hpp"
#include "imgui_session.hpp"
#include "ppm.hpp"
#include "sample_window.hpp"
#include "shadow_renderer.hpp"

#include <bytee/core/log.hpp>
#include <bytee/render/graph/render_graph.hpp>
#include <bytee/render/rhi/instance_factory.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core = bytee::core;
namespace render = bytee::render;
namespace rhi = bytee::render::rhi;
using bytee::samples::FpsCamera;
using bytee::samples::ImGuiPass;
using bytee::samples::SampleWindow;
using bytee::samples::ShadowFrame;
using bytee::samples::ShadowRenderer;
using bytee::samples::Vec3;

namespace {

constexpr uint32_t k_frames_in_flight = 2;

// What the panel edits.
struct Settings {
    float sun_azimuth = 0.9f;    // radians
    float sun_elevation = 0.75f; // radians above the horizon
    bool moving_sun = false;
    ShadowFrame frame;

    // The frame to render from `camera`, for a target of the given size.
    [[nodiscard]] ShadowFrame frame_for(const FpsCamera& camera, core::Extent2D target) const {
        ShadowFrame result = frame;
        result.camera = {.position = camera.position(),
                         .forward = camera.forward(),
                         .vertical_fov = 1.15f,
                         .aspect = static_cast<float>(target.width) / static_cast<float>(target.height)};
        result.to_sun = {std::cos(sun_elevation) * std::sin(sun_azimuth), std::sin(sun_elevation),
                         std::cos(sun_elevation) * std::cos(sun_azimuth)};
        return result;
    }
};

void build_panel(Settings& settings, bool cursor_captured) {
    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos({16, 16}, ImGuiCond_FirstUseEver);
    ImGui::Begin("Cascaded shadow maps", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::Text("%.2f ms (%.0f FPS)", static_cast<double>(1000.0f / io.Framerate), static_cast<double>(io.Framerate));
    ImGui::Text(cursor_captured ? "WASD + mouse; Esc releases the mouse" : "Click outside to capture the mouse");

    ImGui::SeparatorText("Sun");
    ImGui::Checkbox("Moving", &settings.moving_sun);
    ImGui::SliderAngle("Direction", &settings.sun_azimuth, -180.0f, 180.0f);
    ImGui::SliderAngle("Height", &settings.sun_elevation, 5.0f, 90.0f);

    ImGui::SeparatorText("Shadows");
    int view = static_cast<int>(settings.frame.view);
    ImGui::Combo("View", &view, "Lit\0Sun visibility\0Cascades\0");
    settings.frame.view = static_cast<bytee::samples::ShadowView>(view);
    ImGui::SliderFloat("Distance", &settings.frame.cascades.distance, 10.0f, 200.0f, "%.0f m");
    ImGui::SliderFloat("Split", &settings.frame.cascades.split, 0.0f, 1.0f);
    for (const uint32_t resolution : {512u, 1024u, 2048u, 4096u}) {
        if (ImGui::RadioButton(std::to_string(resolution).c_str(), settings.frame.cascades.resolution == resolution)) {
            settings.frame.cascades.resolution = resolution;
        }
        ImGui::SameLine();
    }
    ImGui::Text("Resolution");
    ImGui::End();
}

core::Result<void> render_frame(rhi::Device& device, rhi::Swapchain& swapchain, render::RenderGraph& graph,
                                ShadowRenderer& renderer, ImGuiPass& panel, const ShadowFrame& settings,
                                rhi::SwapchainFrame frame) {
    graph.reset();
    const render::TextureRef backbuffer = graph.import_texture(
        "backbuffer", frame.texture, {.before = rhi::ResourceState::Undefined, .after = rhi::ResourceState::Present});
    BYTEE_TRY(renderer.add_passes(graph, backbuffer, settings));
    panel.set_target(backbuffer);
    graph.add_pass("Panel", panel);
    core::Result<rhi::CommandList> commands = graph.record();
    if (!commands) {
        return std::move(commands).error();
    }
    BYTEE_TRY(device.present(swapchain, std::move(*commands)));
    return {};
}

core::Result<void> save_screenshot(rhi::Device& device, const std::string& path) {
    constexpr core::Extent2D k_size{.width = 1280, .height = 720};
    constexpr rhi::Format k_format = rhi::Format::RGBA8Srgb;
    core::Result<ShadowRenderer> renderer =
        bytee::samples::create_shadow_renderer(device, k_format, 1, bytee::samples::make_box_scene());
    if (!renderer) {
        return std::move(renderer).error();
    }
    core::Result<rhi::Texture> target =
        device.create_texture({.extent = {.width = k_size.width, .height = k_size.height},
                               .format = k_format,
                               .usage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::CopySrc,
                               .debug_name = "screenshot"});
    if (!target) {
        return std::move(target).error();
    }
    render::RenderGraph graph{device};
    const render::TextureRef ref = graph.import_texture(
        "screenshot", *target, {.before = rhi::ResourceState::Undefined, .after = rhi::ResourceState::CopySrc});
    BYTEE_TRY(renderer->add_passes(graph, ref, Settings{}.frame_for(FpsCamera{}, k_size)));
    BYTEE_TRY(graph.execute());
    std::vector<std::byte> pixels(std::size_t{k_size.width} * k_size.height * 4);
    BYTEE_TRY(device.download(*target, pixels, {.before = rhi::ResourceState::CopySrc}));
    if (!bytee::samples::write_ppm(path, k_size.width, k_size.height, pixels)) {
        return core::make_error(core::ErrorCode::InvalidArgument, "cannot write '{}'", path);
    }
    return {};
}

core::Result<uint64_t> run_window(rhi::Device& device, const SampleWindow& window, std::optional<uint64_t> max_frames) {
    core::Result<rhi::Swapchain> swapchain = device.create_swapchain(
        {.window = window.native(), .extent = window.framebuffer_extent(), .frames_in_flight = k_frames_in_flight});
    if (!swapchain) {
        return std::move(swapchain).error();
    }
    const bytee::samples::ImGuiSession imgui_session{window};
    core::Result<ShadowRenderer> renderer = bytee::samples::create_shadow_renderer(
        device, swapchain->format(), k_frames_in_flight, bytee::samples::make_box_scene());
    if (!renderer) {
        return std::move(renderer).error();
    }
    core::Result<ImGuiPass> panel = bytee::samples::create_imgui_pass(device, swapchain->format(), k_frames_in_flight);
    if (!panel) {
        return std::move(panel).error();
    }
    render::RenderGraph graph{device};
    FpsCamera camera;
    bytee::samples::FpsControls controls;
    Settings settings;
    window.set_cursor_captured(!max_frames); // automated runs leave the mouse alone

    using Clock = std::chrono::steady_clock;
    Clock::time_point last_time = Clock::now();
    uint64_t frames = 0;
    while (!window.should_close() && (!max_frames || frames < *max_frames)) {
        window.poll_events();
        const Clock::time_point now = Clock::now();
        const float seconds = std::min(std::chrono::duration<float>(now - last_time).count(), 0.1f);
        last_time = now;
        controls.update(window, camera, seconds);
        if (max_frames) { // automated run: exercise camera and sun motion
            camera.look(0.01f, 0.0f);
        }
        if (settings.moving_sun || max_frames) {
            settings.sun_azimuth = std::remainder(settings.sun_azimuth + seconds * 0.1f, 2.0f * 3.14159265f);
        }

        swapchain->resize(window.framebuffer_extent()); // no-op unless the size changed
        core::Result<rhi::SwapchainFrame> frame = swapchain->acquire();
        if (!frame) {
            return std::move(frame).error();
        }
        if (!frame->is_valid()) {
            window.wait_events(); // minimized: sleep until something happens instead of spinning
            continue;
        }
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        build_panel(settings, window.is_cursor_captured());
        ImGui::Render();
        BYTEE_TRY(render_frame(device, *swapchain, graph, *renderer, *panel,
                               settings.frame_for(camera, swapchain->extent()), *frame));
        ++frames;
    }
    BYTEE_TRY(device.wait_idle());
    return frames;
}

} // namespace

int main(int argc, char** argv) {
    core::ConsoleLogSink sink;
    core::Logger logger{sink, core::LogLevel::Info};
    const bool screenshot = argc == 3 && std::string_view{argv[1]} == "--screenshot";

    SampleWindow window; // stays empty for a screenshot
    if (!screenshot) {
        core::Result<SampleWindow> created =
            bytee::samples::create_sample_window("ByteRender — 06_shadows", {.width = 1280, .height = 720});
        if (!created) {
            logger.error("{}", created.error().message());
            return 1;
        }
        window = std::move(*created);
    }
    const rhi::InstanceFactory factory{logger};
    core::Result<rhi::Instance> instance =
        factory.create_instance({.app_name = "06_shadows", .enable_validation = true});
    if (!instance) {
        logger.error("cannot create an instance: {}", instance.error().message());
        return 1;
    }
    core::Result<rhi::Device> device = instance->create_device({.debug_name = "Shadows Device"});
    if (!device) {
        logger.error("cannot create a device: {}", device.error().message());
        return 1;
    }

    if (screenshot) {
        if (auto saved = save_screenshot(*device, argv[2]); !saved) {
            logger.error("screenshot failed: {}", saved.error().message());
            return 1;
        }
        logger.info("rendered on {} -> {}", device->adapter().name, argv[2]);
        return 0;
    }
    const core::Result<uint64_t> frames = run_window(*device, window, bytee::samples::frame_limit(argc, argv));
    if (!frames) {
        logger.error("{}", frames.error().message());
        return 1;
    }
    logger.info("presented {} frames on {}", *frames, device->adapter().name);
    return 0;
}
