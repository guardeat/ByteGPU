// Render graph (GPU tests): building, compiling (culling, validation, barriers) and executing, verified on images.
// The fixture fails on any validation warning or error, so missing or wrong automatic barriers fail the tests.

#include "fullscreen_uv.vert.hpp"
#include "gradient.comp.hpp"
#include "support/error_text.hpp"
#include "support/gpu_fixture.hpp"
#include "support/image.hpp"
#include "textured.frag.hpp"

#include <bytee/gpu/graph/render_graph.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <format>
#include <span>
#include <string>
#include <vector>

namespace core = bytee::core;
namespace gpu = bytee::gpu;
using bytee::tests::DeviceFixture;
using bytee::tests::Rgba8;
using bytee::tests::Rgba8Image;
using gpu::ResourceState;
using gpu::graph::GraphBarrier;
using gpu::graph::ResourceAccess;
using gpu::graph::ResourceKind;

namespace {

constexpr gpu::graph::TextureDesc k_color_desc{.extent = {.width = 64, .height = 32},
                                               .format = gpu::Format::RGBA8Unorm};

// Draws into a new color texture and a new depth texture.
class ScenePass {
private:
    gpu::graph::TextureRef color_;
    gpu::graph::TextureRef depth_;

public:
    [[nodiscard]] gpu::graph::TextureRef color() const noexcept { return color_; }
    [[nodiscard]] gpu::graph::TextureRef depth() const noexcept { return depth_; }

    void setup(gpu::graph::PassBuilder& builder) {
        color_ = builder.create_texture("scene color", k_color_desc);
        depth_ =
            builder.create_texture("scene depth", {.extent = k_color_desc.extent, .format = gpu::Format::D32Float});
        builder.color_attachment({.texture = color_, .clear = {.r = 0.1f}});
        builder.depth_attachment({.texture = depth_});
    }
    void execute(gpu::graph::PassContext& /*context*/) {}
};

// Reads its input and writes a new texture of the same shape (compute).
class BlurPass {
private:
    gpu::graph::TextureRef input_;
    gpu::graph::TextureRef output_;

public:
    void set_input(gpu::graph::TextureRef input) noexcept { input_ = input; }
    [[nodiscard]] gpu::graph::TextureRef output() const noexcept { return output_; }

    void setup(gpu::graph::PassBuilder& builder) {
        builder.read(input_);
        output_ = builder.create_texture("blurred", builder.desc(input_));
        builder.write(output_);
    }
    void execute(gpu::graph::PassContext& /*context*/) {}
};

struct NoExecute {
    void setup(gpu::graph::PassBuilder& builder);
};

struct WrongSetup {
    void setup(int value);
    void execute(gpu::graph::PassContext& context);
};

} // namespace

static_assert(gpu::graph::RenderPass<ScenePass>);
static_assert(gpu::graph::RenderPass<BlurPass>);
static_assert(!gpu::graph::RenderPass<NoExecute>);
static_assert(!gpu::graph::RenderPass<WrongSetup>);
static_assert(!gpu::graph::RenderPass<int>);
static_assert(sizeof(gpu::graph::TextureRef) == sizeof(uint32_t));

TEST_CASE_FIXTURE(DeviceFixture, "Passes run setup when added, so outputs feed the next pass") {
    gpu::graph::RenderGraph graph{device};
    ScenePass scene;
    BlurPass blur;

    graph.add_pass("Scene", scene);
    REQUIRE(scene.color().is_valid()); // known right after add_pass
    blur.set_input(scene.color());
    graph.add_pass("Blur", blur);

    REQUIRE(graph.pass_count() == 2);
    CHECK(graph.pass(0).name == "Scene");
    CHECK(graph.pass(1).name == "Blur");
    CHECK(graph.texture_count() == 3);

    const gpu::graph::TextureView blurred = graph.texture(blur.output());
    CHECK(blurred.name == "blurred");
    CHECK_FALSE(blurred.imported.has_value());
    CHECK(blurred.desc.extent == k_color_desc.extent); // shape taken from the input
    CHECK(blurred.desc.format == k_color_desc.format);
}

TEST_CASE_FIXTURE(DeviceFixture, "Accesses and attachments are recorded per pass, in declaration order") {
    gpu::graph::RenderGraph graph{device};
    ScenePass scene;
    BlurPass blur;
    graph.add_pass("Scene", scene);
    blur.set_input(scene.color());
    graph.add_pass("Blur", blur);

    const gpu::graph::PassView scene_view = graph.pass(0);
    const std::vector<ResourceAccess> scene_accesses{scene_view.accesses.begin(), scene_view.accesses.end()};
    CHECK(scene_accesses == std::vector<ResourceAccess>{
                                {ResourceKind::Texture, scene.color().index(), ResourceState::ColorAttachment, true},
                                {ResourceKind::Texture, scene.depth().index(), ResourceState::DepthWrite, true},
                            });
    REQUIRE(scene_view.colors.size() == 1);
    CHECK(scene_view.colors[0].texture == scene.color());
    CHECK(scene_view.colors[0].clear.r == doctest::Approx(0.1f));
    REQUIRE(scene_view.depth.has_value());
    CHECK(scene_view.depth->texture == scene.depth());

    const gpu::graph::PassView blur_view = graph.pass(1);
    const std::vector<ResourceAccess> blur_accesses{blur_view.accesses.begin(), blur_view.accesses.end()};
    CHECK(blur_accesses == std::vector<ResourceAccess>{
                               {ResourceKind::Texture, scene.color().index(), ResourceState::ShaderRead, false},
                               {ResourceKind::Texture, blur.output().index(), ResourceState::ShaderWrite, true},
                           });
    CHECK(blur_view.colors.empty());
    CHECK_FALSE(blur_view.depth.has_value());
}

TEST_CASE_FIXTURE(DeviceFixture, "Imported resources take their shape from the device and keep their states") {
    gpu::Texture texture = device
                               .create_texture({.extent = {.width = 16, .height = 8},
                                                .format = gpu::Format::RGBA16Float,
                                                .usage = gpu::TextureUsage::ColorAttachment})
                               .value();
    gpu::Buffer buffer =
        device.create_buffer({.size = 256, .usage = gpu::BufferUsage::Storage, .memory = gpu::MemoryLocation::Readback})
            .value();

    gpu::graph::RenderGraph graph{device};
    const gpu::graph::TextureRef target =
        graph.import_texture("target", texture, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc});
    const gpu::graph::BufferRef results =
        graph.import_buffer("results", buffer, {.before = ResourceState::Undefined, .after = ResourceState::HostRead});

    const gpu::graph::TextureView target_view = graph.texture(target);
    CHECK(target_view.name == "target");
    REQUIRE(target_view.imported.has_value());
    CHECK(*target_view.imported == texture.handle());
    CHECK(target_view.desc.extent == core::Extent3D{.width = 16, .height = 8});
    CHECK(target_view.desc.format == gpu::Format::RGBA16Float);
    CHECK(target_view.states.after == ResourceState::CopySrc);

    const gpu::graph::BufferView results_view = graph.buffer(results);
    REQUIRE(results_view.imported.has_value());
    CHECK(*results_view.imported == buffer.handle());
    CHECK(results_view.desc.size == 256);
    CHECK(results_view.states.after == ResourceState::HostRead);
}

TEST_CASE_FIXTURE(DeviceFixture, "Names stay intact as the graph grows, and reset() starts over") {
    gpu::graph::RenderGraph graph{device};
    struct NamedPass {
        gpu::graph::TextureRef texture;
        void setup(gpu::graph::PassBuilder& builder) { texture = builder.create_texture("t", k_color_desc); }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    std::vector<NamedPass> passes(100);
    for (std::size_t frame = 0; frame < 2; ++frame) {
        graph.reset();
        CHECK(graph.pass_count() == 0);
        CHECK(graph.texture_count() == 0);
        for (std::size_t i = 0; i < passes.size(); ++i) {
            graph.add_pass(std::format("pass number {}", i), passes[i]);
        }
        REQUIRE(graph.pass_count() == passes.size());
        CHECK(passes.front().texture.index() == 0); // references start over after reset()
        for (uint32_t i = 0; i < graph.pass_count(); ++i) {
            CHECK(graph.pass(i).name == std::format("pass number {}", i));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Compile and execute

namespace {

constexpr uint32_t k_width = 37;
constexpr uint32_t k_height = 21;

struct GradientPushConstants {
    uint32_t output_index = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct SamplePushConstants {
    uint32_t texture_index = 0;
    uint32_t sampler_index = 0;
    float lod = 0.0f;
    uint32_t use_lod = 0;
};

// Compute: writes a gradient into a new transient texture.
class GradientPass {
private:
    gpu::ComputePipeline pipeline_;
    gpu::graph::TextureRef output_;
    gpu::TextureHandle last_output_; // the GPU texture used in the last execute (pool reuse checks)

public:
    explicit GradientPass(gpu::Device& device)
        : pipeline_(device.create_compute_pipeline({.shader = {.spirv = shaders::gradient_comp}}).value()) {}

    [[nodiscard]] gpu::graph::TextureRef output() const noexcept { return output_; }
    [[nodiscard]] gpu::TextureHandle last_output() const noexcept { return last_output_; }

    void setup(gpu::graph::PassBuilder& builder) {
        output_ = builder.create_texture(
            "gradient", {.extent = {.width = k_width, .height = k_height}, .format = gpu::Format::RGBA8Unorm});
        builder.write(output_, ResourceState::ShaderWrite);
    }
    void execute(gpu::graph::PassContext& context) {
        last_output_ = context.texture(output_);
        context.commands().bind_pipeline(pipeline_);
        context.commands().push_constants(GradientPushConstants{
            .output_index = gpu::bindless_index(last_output_), .width = k_width, .height = k_height});
        context.commands().dispatch(gpu::dispatch_group_count(k_width, 8), gpu::dispatch_group_count(k_height, 8));
    }
};

// Raster: samples its input into a color target, one texel per pixel.
class CopyPass {
private:
    gpu::GraphicsPipeline pipeline_;
    gpu::Sampler sampler_;
    gpu::graph::TextureRef input_;
    gpu::graph::TextureRef target_;

public:
    explicit CopyPass(gpu::Device& device) {
        static constexpr std::array k_formats{gpu::Format::RGBA8Unorm};
        pipeline_ = device
                        .create_graphics_pipeline({.vertex = {.spirv = shaders::fullscreen_uv_vert},
                                                   .fragment = {.spirv = shaders::textured_frag},
                                                   .color_formats = k_formats})
                        .value();
        sampler_ = device
                       .create_sampler({.mag_filter = gpu::Filter::Nearest,
                                        .min_filter = gpu::Filter::Nearest,
                                        .mipmap_mode = gpu::MipmapMode::Nearest,
                                        .address_u = gpu::AddressMode::ClampToEdge,
                                        .address_v = gpu::AddressMode::ClampToEdge})
                       .value();
    }

    void set_input(gpu::graph::TextureRef input) noexcept { input_ = input; }
    void set_target(gpu::graph::TextureRef target) noexcept { target_ = target; }

    void setup(gpu::graph::PassBuilder& builder) {
        builder.read(input_, ResourceState::ShaderRead);
        builder.color_attachment({.texture = target_});
    }
    void execute(gpu::graph::PassContext& context) {
        context.commands().bind_pipeline(pipeline_);
        context.commands().push_constants(
            SamplePushConstants{.texture_index = gpu::bindless_index(context.texture(input_)),
                                .sampler_index = gpu::bindless_index(sampler_)});
        context.commands().draw(3);
    }
};

// Writes a transient nobody reads: must be culled (and its texture never created).
class UnusedPass {
private:
    gpu::graph::TextureRef output_;

public:
    bool executed = false;

    void setup(gpu::graph::PassBuilder& builder) {
        output_ = builder.create_texture("unused", k_color_desc);
        builder.color_attachment({.texture = output_});
    }
    void execute(gpu::graph::PassContext& /*context*/) { executed = true; }
};

Rgba8Image expected_gradient() {
    Rgba8Image expected{.width = k_width, .height = k_height};
    for (uint32_t y = 0; y < k_height; ++y) {
        for (uint32_t x = 0; x < k_width; ++x) {
            expected.pixels.push_back(Rgba8{static_cast<uint8_t>(x * 4), static_cast<uint8_t>(y * 4), 128, 255});
        }
    }
    return expected;
}

gpu::Texture make_target(gpu::Device& device) {
    return device
        .create_texture(
            {.extent = {.width = k_width, .height = k_height},
             .format = gpu::Format::RGBA8Unorm,
             .usage = gpu::TextureUsage::ColorAttachment | gpu::TextureUsage::CopySrc | gpu::TextureUsage::CopyDst,
             .debug_name = "graph target"})
        .value();
}

// Gradient (compute) -> copy (draw) into `target`, plus an unused pass in between.
void build_frame(gpu::graph::RenderGraph& graph, GradientPass& gradient, UnusedPass& unused, CopyPass& copy,
                 gpu::TextureHandle target) {
    graph.reset();
    graph.add_pass("Gradient", gradient);
    graph.add_pass("Unused", unused);
    copy.set_input(gradient.output());
    copy.set_target(
        graph.import_texture("target", target, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc}));
    graph.add_pass("Copy", copy);
}

} // namespace

TEST_CASE_FIXTURE(DeviceFixture, "Graph execution: compute feeds a draw, all barriers automatic") {
    gpu::Texture target = make_target(device);
    GradientPass gradient{device};
    UnusedPass unused;
    CopyPass copy{device};
    gpu::graph::RenderGraph graph{device};
    build_frame(graph, gradient, unused, copy, target);

    auto done = graph.execute();
    REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));
    CHECK_FALSE(unused.executed);
    const Rgba8Image image = bytee::tests::read_rgba8(device, target, ResourceState::CopySrc);
    bytee::tests::check_image(image, expected_gradient(), 0, "graph_compute_then_draw");
}

TEST_CASE_FIXTURE(DeviceFixture, "Compile: culling, transient usages and barriers") {
    gpu::Texture target = make_target(device);
    GradientPass gradient{device};
    UnusedPass unused;
    CopyPass copy{device};
    gpu::graph::RenderGraph graph{device};
    build_frame(graph, gradient, unused, copy, target);
    const auto result = graph.compile();
    REQUIRE_MESSAGE(result.has_value(), bytee::tests::error_text(result));

    CHECK_FALSE(graph.pass(0).culled);
    CHECK(graph.pass(1).culled);
    CHECK_FALSE(graph.pass(2).culled);

    const gpu::graph::TextureView gradient_view = graph.texture(gradient.output());
    CHECK(gradient_view.used);
    CHECK(gradient_view.usage == (gpu::TextureUsage::Storage | gpu::TextureUsage::Sampled));
    CHECK_FALSE(graph.texture(gpu::graph::TextureRef{1}).used); // the unused pass's texture is never created

    const uint32_t gradient_index = gradient.output().index();
    const uint32_t target_index = 2;
    const auto barriers = [&](uint32_t pass) {
        const gpu::graph::PassView view = graph.pass(pass);
        return std::vector<GraphBarrier>{view.barriers.begin(), view.barriers.end()};
    };
    CHECK(barriers(0) ==
          std::vector<GraphBarrier>{
              {ResourceKind::Texture, gradient_index, ResourceState::Undefined, ResourceState::ShaderWrite},
          });
    CHECK(barriers(1).empty());
    CHECK(barriers(2) ==
          std::vector<GraphBarrier>{
              {ResourceKind::Texture, gradient_index, ResourceState::ShaderWrite, ResourceState::ShaderRead},
              {ResourceKind::Texture, target_index, ResourceState::Undefined, ResourceState::ColorAttachment},
          });
    const std::vector<GraphBarrier> final{graph.final_barriers().begin(), graph.final_barriers().end()};
    CHECK(final == std::vector<GraphBarrier>{
                       {ResourceKind::Texture, target_index, ResourceState::ColorAttachment, ResourceState::CopySrc},
                   });
}

TEST_CASE_FIXTURE(DeviceFixture, "Reads of the same state need no barrier; imported resources always reach 'after'") {
    gpu::Texture texture = make_target(device);
    gpu::graph::RenderGraph graph{device};
    struct Reader {
        gpu::graph::TextureRef input;
        gpu::graph::TextureRef output;
        void setup(gpu::graph::PassBuilder& builder) {
            builder.read(input, ResourceState::CopySrc);
            output = builder.create_texture("copy", k_color_desc);
            builder.write(output, ResourceState::CopyDst);
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    struct Sink { // keeps the readers alive by consuming their outputs into an imported texture
        std::vector<gpu::graph::TextureRef> inputs;
        gpu::graph::TextureRef target;
        void setup(gpu::graph::PassBuilder& builder) {
            for (const gpu::graph::TextureRef input : inputs) {
                builder.read(input, ResourceState::CopySrc);
            }
            builder.write(target, ResourceState::CopyDst);
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    const gpu::graph::TextureRef source =
        graph.import_texture("source", texture, {.before = ResourceState::CopySrc, .after = ResourceState::CopySrc});
    gpu::Texture other = make_target(device);
    const gpu::graph::TextureRef untouched = graph.import_texture(
        "untouched", other, {.before = ResourceState::Undefined, .after = ResourceState::ShaderRead});
    Reader first{.input = source};
    Reader second{.input = source};
    graph.add_pass("First", first);
    graph.add_pass("Second", second);
    gpu::Texture sink_texture = make_target(device);
    Sink sink_pass{.inputs = {first.output, second.output},
                   .target = graph.import_texture(
                       "sink", sink_texture, {.before = ResourceState::Undefined, .after = ResourceState::CopyDst})};
    graph.add_pass("Sink", sink_pass);
    REQUIRE(graph.compile().has_value());

    // The first read waits for work before the graph; the second read of the same state needs nothing.
    REQUIRE(graph.pass(0).barriers.size() == 2);
    CHECK(graph.pass(0).barriers[0] ==
          GraphBarrier{ResourceKind::Texture, source.index(), ResourceState::CopySrc, ResourceState::CopySrc});
    REQUIRE(graph.pass(1).barriers.size() == 1); // only its own output
    CHECK(graph.pass(1).barriers[0].resource == second.output.index());

    const auto& final = graph.final_barriers();
    CHECK(std::ranges::find(final, GraphBarrier{ResourceKind::Texture, untouched.index(), ResourceState::Undefined,
                                                ResourceState::ShaderRead}) != final.end());
    CHECK(std::ranges::none_of(final, [&](const GraphBarrier& barrier) { return barrier.resource == source.index(); }));
}

TEST_CASE_FIXTURE(DeviceFixture, "Compile rejects reads before writes and transients in host-only states") {
    gpu::Texture target = make_target(device);
    gpu::Buffer results =
        device.create_buffer({.size = 64, .usage = gpu::BufferUsage::Storage, .memory = gpu::MemoryLocation::Readback})
            .value();

    struct ReadsUnwritten {
        gpu::graph::TextureRef target;
        void setup(gpu::graph::PassBuilder& builder) {
            builder.read(builder.create_texture("never written", k_color_desc));
            builder.color_attachment({.texture = target});
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    struct HostReadTransient {
        gpu::graph::BufferRef results;
        void setup(gpu::graph::PassBuilder& builder) {
            builder.write(builder.create_buffer("scratch", {.size = 64}), ResourceState::HostRead);
            builder.write(results);
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };

    gpu::graph::RenderGraph graph{device};
    ReadsUnwritten reader{.target = graph.import_texture(
                              "target", target, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc})};
    graph.add_pass("Reader", reader);
    auto compiled = graph.compile();
    REQUIRE_FALSE(compiled.has_value());
    CHECK(compiled.error().code() == core::ErrorCode::InvalidArgument);
    CHECK(compiled.error().message() == "render graph: pass 'Reader' reads 'never written' before any pass writes it");

    graph.reset();
    HostReadTransient host{
        .results = graph.import_buffer("results", results,
                                       {.before = ResourceState::Undefined, .after = ResourceState::HostRead})};
    graph.add_pass("Host read", host);
    compiled = graph.compile();
    REQUIRE_FALSE(compiled.has_value());
    CHECK(compiled.error().message().find("transient buffer 'scratch' in state HostRead") != std::string::npos);
}

TEST_CASE_FIXTURE(DeviceFixture, "Transients are reused across frames and released when unused") {
    gpu::Texture target = make_target(device);
    GradientPass gradient{device};
    UnusedPass unused;
    CopyPass copy{device};
    gpu::graph::RenderGraph graph{device};

    build_frame(graph, gradient, unused, copy, target);
    REQUIRE(graph.execute().has_value());
    const gpu::TextureHandle first = gradient.last_output();
    CHECK(graph.pooled_texture_count() == 1);

    build_frame(graph, gradient, unused, copy, target);
    REQUIRE(graph.execute().has_value());
    CHECK(gradient.last_output() == first); // same GPU texture, no new allocation
    CHECK(graph.pooled_texture_count() == 1);

    for (uint64_t frame = 0; frame <= gpu::graph::RenderGraph::k_transient_keep_frames; ++frame) {
        graph.reset(); // frames without the gradient pass
    }
    CHECK(graph.pooled_texture_count() == 0);
    REQUIRE(device.wait_idle().has_value());
}

// ---------------------------------------------------------------------------------------------------------------------
// Tooling: Graphviz dump, validation of attachments and imported usages

TEST_CASE_FIXTURE(DeviceFixture, "The Graphviz dump shows passes, resources, states and culling") {
    gpu::Texture target = make_target(device);
    GradientPass gradient{device};
    UnusedPass unused;
    CopyPass copy{device};
    gpu::graph::RenderGraph graph{device};
    build_frame(graph, gradient, unused, copy, target);
    REQUIRE(graph.compile().has_value());

    const std::string dot = graph.to_graphviz();
    CHECK(dot.starts_with("digraph RenderGraph {"));
    CHECK(dot.ends_with("}\n"));
    CHECK(dot.find(R"dot(pass0 [label="Gradient", shape=box, style="filled")dot") != std::string::npos);
    CHECK(dot.find(R"dot(pass1 [label="Unused (culled)", shape=box, style="filled,dashed")dot") != std::string::npos);
    CHECK(dot.find(R"dot(texture0 [label="gradient\n37x21 RGBA8Unorm", shape=ellipse])dot") != std::string::npos);
    CHECK(dot.find(R"dot(texture2 [label="target\n37x21 RGBA8Unorm", shape=ellipse, style=bold])dot") !=
          std::string::npos);
    CHECK(dot.find(R"dot(pass0 -> texture0 [label="ShaderWrite"])dot") != std::string::npos);
    CHECK(dot.find(R"dot(texture0 -> pass2 [label="ShaderRead"])dot") != std::string::npos);
    CHECK(dot.find(R"dot(pass2 -> texture2 [label="ColorAttachment"])dot") != std::string::npos);
}

TEST_CASE_FIXTURE(DeviceFixture, "Graphviz names are escaped") {
    gpu::graph::RenderGraph graph{device};
    struct Quoted {
        void setup(gpu::graph::PassBuilder& builder) {
            (void)builder.create_buffer(R"dot(a "quoted" \ name)dot", {.size = 4});
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    Quoted quoted;
    graph.add_pass(R"(say "hi")", quoted);
    const std::string dot = graph.to_graphviz();
    CHECK(dot.find(R"dot(label="say \"hi\"")dot") != std::string::npos);
    CHECK(dot.find(R"dot(label="a \"quoted\" \\ name\n4 bytes")dot") != std::string::npos);
}

TEST_CASE_FIXTURE(DeviceFixture,
                  "Compile rejects attachments of different sizes and imports without the needed usage") {
    struct TwoTargets {
        gpu::graph::TextureRef first;
        gpu::graph::TextureRef second;
        void setup(gpu::graph::PassBuilder& builder) {
            builder.color_attachment({.texture = first});
            builder.color_attachment({.texture = second});
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    gpu::Texture big = make_target(device);
    gpu::Texture small = device
                             .create_texture({.extent = {.width = 8, .height = 8},
                                              .format = gpu::Format::RGBA8Unorm,
                                              .usage = gpu::TextureUsage::ColorAttachment})
                             .value();
    gpu::Texture sampled_only = device
                                    .create_texture({.extent = {.width = 8, .height = 8},
                                                     .format = gpu::Format::RGBA8Unorm,
                                                     .usage = gpu::TextureUsage::Sampled})
                                    .value();
    const gpu::graph::ImportedStates states{.before = ResourceState::Undefined,
                                            .after = ResourceState::ColorAttachment};

    gpu::graph::RenderGraph graph{device};
    TwoTargets mismatched{.first = graph.import_texture("big", big, states),
                          .second = graph.import_texture("small", small, states)};
    graph.add_pass("Two targets", mismatched);
    auto compiled = graph.compile();
    REQUIRE_FALSE(compiled.has_value());
    CHECK(compiled.error().code() == core::ErrorCode::InvalidArgument);
    CHECK(compiled.error().message() ==
          "render graph: pass 'Two targets' has attachments of different sizes ('big' 37x21, 'small' 8x8)");

    graph.reset();
    TwoTargets wrong_usage{.first = graph.import_texture("small", small, states),
                           .second = graph.import_texture("sampled only", sampled_only, states)};
    graph.add_pass("Wrong usage", wrong_usage);
    compiled = graph.compile();
    REQUIRE_FALSE(compiled.has_value());
    CHECK(compiled.error().message() == "render graph: pass 'Wrong usage' uses 'sampled only' as ColorAttachment, but "
                                        "it was created without the usage flags that state needs");
}

// ---------------------------------------------------------------------------------------------------------------------
// Mip levels and array layers

namespace {

// Clears one mip level of one layer to a gray level.
struct ClearSubresource {
    gpu::graph::TextureRef texture;
    uint32_t mip_level = 0;
    uint32_t array_layer = 0;
    float shade = 0.0f;

    void setup(gpu::graph::PassBuilder& builder) {
        builder.color_attachment({.texture = texture,
                                  .mip_level = mip_level,
                                  .array_layer = array_layer,
                                  .clear = {shade, shade, shade, 1.0f}});
    }
    void execute(gpu::graph::PassContext& /*context*/) {}
};

// Shadow cascades: each pass renders one layer of a depth array the first one creates.
struct CascadePass {
    gpu::graph::TextureRef* cascades = nullptr;
    uint32_t layer = 0;

    void setup(gpu::graph::PassBuilder& builder) {
        if (layer == 0) {
            *cascades = builder.create_texture(
                "cascades",
                {.extent = {.width = 32, .height = 32}, .array_layers = 4, .format = gpu::Format::D32Float});
        }
        builder.depth_attachment({.texture = *cascades, .array_layer = layer});
    }
    void execute(gpu::graph::PassContext& /*context*/) {}
};

struct LightingPass {
    gpu::graph::TextureRef cascades;
    gpu::graph::TextureRef target;

    void setup(gpu::graph::PassBuilder& builder) {
        builder.read(cascades);
        builder.color_attachment({.texture = target});
    }
    void execute(gpu::graph::PassContext& /*context*/) {}
};

std::vector<GraphBarrier> to_vector(std::span<const GraphBarrier> barriers) {
    return {barriers.begin(), barriers.end()};
}

} // namespace

TEST_CASE_FIXTURE(DeviceFixture, "Layers written by separate passes are read behind one barrier") {
    gpu::Texture target = make_target(device);
    gpu::graph::RenderGraph graph{device};
    gpu::graph::TextureRef cascades;
    std::array<CascadePass, 4> passes{};
    for (uint32_t layer = 0; layer < passes.size(); ++layer) {
        passes[layer] = {.cascades = &cascades, .layer = layer};
        graph.add_pass(std::format("Cascade {}", layer), passes[layer]);
    }
    LightingPass lighting{.cascades = cascades,
                          .target = graph.import_texture(
                              "target", target, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc})};
    graph.add_pass("Lighting", lighting);
    const auto compiled = graph.compile();
    REQUIRE_MESSAGE(compiled.has_value(), bytee::tests::error_text(compiled));

    for (uint32_t layer = 0; layer < passes.size(); ++layer) { // each cascade touches its own layer only
        CHECK_FALSE(graph.pass(layer).culled);
        CHECK(to_vector(graph.pass(layer).barriers) ==
              std::vector<GraphBarrier>{{.kind = ResourceKind::Texture,
                                         .resource = cascades.index(),
                                         .before = ResourceState::Undefined,
                                         .after = ResourceState::DepthWrite,
                                         .range = {.base_array_layer = layer}}});
    }
    CHECK(graph.pass(4).barriers.front() == GraphBarrier{.kind = ResourceKind::Texture,
                                                         .resource = cascades.index(),
                                                         .before = ResourceState::DepthWrite,
                                                         .after = ResourceState::ShaderRead,
                                                         .range = {.array_layer_count = 4}});
    CHECK(graph.pass(4).barriers.size() == 2); // the cascades and the target
    CHECK(graph.to_graphviz().find("DepthWrite (mip 0, layer 2)") != std::string::npos);

    const auto done = graph.execute(); // validation checks every layer's layout
    REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));
    REQUIRE(device.wait_idle().has_value());
}

TEST_CASE_FIXTURE(DeviceFixture, "Reading an array with a layer nobody wrote is an error") {
    gpu::Texture target = make_target(device);
    gpu::graph::RenderGraph graph{device};
    gpu::graph::TextureRef cascades;
    std::array<CascadePass, 3> passes{}; // of four layers
    for (uint32_t layer = 0; layer < passes.size(); ++layer) {
        passes[layer] = {.cascades = &cascades, .layer = layer};
        graph.add_pass("Cascade", passes[layer]);
    }
    LightingPass lighting{.cascades = cascades,
                          .target = graph.import_texture(
                              "target", target, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc})};
    graph.add_pass("Lighting", lighting);
    const auto compiled = graph.compile();
    REQUIRE_FALSE(compiled.has_value());
    CHECK(compiled.error().code() == core::ErrorCode::InvalidArgument);
    CHECK(compiled.error().message() ==
          "render graph: pass 'Lighting' reads 'cascades' (mip 0, layer 3) before any pass writes it");
}

TEST_CASE_FIXTURE(DeviceFixture, "A pass is culled when nobody needs the layer it renders") {
    gpu::Texture target = make_target(device);
    gpu::graph::RenderGraph graph{device};
    gpu::graph::TextureRef layers;
    struct FirstLayer {
        gpu::graph::TextureRef* layers;
        void setup(gpu::graph::PassBuilder& builder) {
            *layers = builder.create_texture(
                "layers", {.extent = k_color_desc.extent, .array_layers = 2, .format = k_color_desc.format});
            builder.color_attachment({.texture = *layers, .array_layer = 0});
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    struct SecondLayerAndTarget { // executes because the target is imported
        gpu::graph::TextureRef layers;
        gpu::graph::TextureRef target;
        void setup(gpu::graph::PassBuilder& builder) {
            builder.color_attachment({.texture = layers, .array_layer = 1});
            builder.write(target, ResourceState::CopyDst);
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    FirstLayer first{.layers = &layers};
    graph.add_pass("First layer", first);
    SecondLayerAndTarget second{
        .layers = layers,
        .target = graph.import_texture("target", target,
                                       {.before = ResourceState::Undefined, .after = ResourceState::CopySrc})};
    graph.add_pass("Second layer", second);
    REQUIRE(graph.compile().has_value());
    CHECK(graph.pass(0).culled);
    CHECK_FALSE(graph.pass(1).culled);
}

TEST_CASE_FIXTURE(DeviceFixture, "Barriers merge only neighbours that come from the same state") {
    gpu::Texture texture =
        device
            .create_texture({.extent = {.width = 8, .height = 8},
                             .mip_levels = 3,
                             .array_layers = 3,
                             .format = gpu::Format::RGBA8Unorm,
                             .usage = gpu::TextureUsage::ColorAttachment | gpu::TextureUsage::CopySrc})
            .value();
    gpu::graph::RenderGraph graph{device};
    const gpu::graph::TextureRef ref =
        graph.import_texture("texture", texture, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc});
    ClearSubresource clear{.texture = ref, .mip_level = 1, .array_layer = 1};
    graph.add_pass("Clear the middle", clear);
    REQUIRE(graph.compile().has_value());

    const auto barrier = [&](ResourceState before, gpu::graph::TextureRange range) {
        return GraphBarrier{.kind = ResourceKind::Texture,
                            .resource = ref.index(),
                            .before = before,
                            .after = ResourceState::CopySrc,
                            .range = range};
    };
    CHECK(to_vector(graph.final_barriers()) ==
          std::vector<GraphBarrier>{
              barrier(ResourceState::Undefined, {.base_mip_level = 0, .array_layer_count = 3}),
              barrier(ResourceState::Undefined, {.base_mip_level = 1, .base_array_layer = 0}),
              barrier(ResourceState::ColorAttachment, {.base_mip_level = 1, .base_array_layer = 1}),
              barrier(ResourceState::Undefined, {.base_mip_level = 1, .base_array_layer = 2}),
              barrier(ResourceState::Undefined, {.base_mip_level = 2, .array_layer_count = 3}),
          });
    REQUIRE(graph.execute().has_value());
    REQUIRE(device.wait_idle().has_value());
}

TEST_CASE_FIXTURE(DeviceFixture, "Every mip and layer rendered by its own pass, read back") {
    constexpr uint32_t k_layers = 3;
    constexpr core::Extent3D k_extent{.width = 16, .height = 8};
    const uint32_t mips = gpu::full_mip_count(k_extent);
    gpu::Texture texture =
        device
            .create_texture({.extent = k_extent,
                             .mip_levels = mips,
                             .array_layers = k_layers,
                             .format = gpu::Format::RGBA8Unorm,
                             .usage = gpu::TextureUsage::ColorAttachment | gpu::TextureUsage::CopySrc})
            .value();
    const auto value = [](uint32_t mip, uint32_t layer) { return static_cast<uint8_t>(10 + 40 * layer + 5 * mip); };
    gpu::graph::RenderGraph graph{device};
    const gpu::graph::TextureRef ref =
        graph.import_texture("texture", texture, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc});
    std::vector<ClearSubresource> passes;
    for (uint32_t layer = 0; layer < k_layers; ++layer) {
        for (uint32_t mip = 0; mip < mips; ++mip) {
            passes.push_back({.texture = ref,
                              .mip_level = mip,
                              .array_layer = layer,
                              .shade = static_cast<float>(value(mip, layer)) / 255.0f});
        }
    }
    for (ClearSubresource& pass : passes) {
        graph.add_pass("Clear", pass);
    }
    const auto done = graph.execute();
    REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));
    CHECK(graph.final_barriers().size() == 1); // all rendered: one state, one barrier

    for (uint32_t layer = 0; layer < k_layers; ++layer) {
        for (uint32_t mip = 0; mip < mips; ++mip) {
            const core::Extent3D size = gpu::mip_extent(k_extent, mip);
            const uint8_t shade = value(mip, layer);
            bytee::tests::check_image(
                bytee::tests::read_rgba8(device, texture, ResourceState::CopySrc, mip, layer),
                bytee::tests::solid_image(size.width, size.height, Rgba8{shade, shade, shade, 255}), 0,
                std::format("graph_mip{}_layer{}", mip, layer));
        }
    }
}

TEST_CASE_FIXTURE(DeviceFixture, "Attachment sizes are compared at their mip levels") {
    struct TwoTargets {
        gpu::graph::TextureRef big;
        gpu::graph::TextureRef small;
        uint32_t big_mip = 0;
        void setup(gpu::graph::PassBuilder& builder) {
            builder.color_attachment({.texture = big, .mip_level = big_mip});
            builder.color_attachment({.texture = small});
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    const auto make = [&](uint32_t size, uint32_t mips) {
        return device
            .create_texture({.extent = {.width = size, .height = size},
                             .mip_levels = mips,
                             .format = gpu::Format::RGBA8Unorm,
                             .usage = gpu::TextureUsage::ColorAttachment})
            .value();
    };
    gpu::Texture big = make(16, 2);
    gpu::Texture small = make(8, 1);
    const gpu::graph::ImportedStates states{.before = ResourceState::Undefined,
                                            .after = ResourceState::ColorAttachment};
    gpu::graph::RenderGraph graph{device};
    for (const uint32_t mip : {0u, 1u}) {
        graph.reset();
        TwoTargets pass{.big = graph.import_texture("big", big, states),
                        .small = graph.import_texture("small", small, states),
                        .big_mip = mip};
        graph.add_pass("Two targets", pass);
        CHECK(graph.compile().has_value() == (mip == 1)); // 16x16 against 8x8, then 8x8 against 8x8
    }
}

TEST_CASE_FIXTURE(DeviceFixture, "Mip levels of one layer keep their own barrier when their states differ") {
    gpu::Texture texture =
        device
            .create_texture({.extent = {.width = 8, .height = 8},
                             .mip_levels = 4,
                             .format = gpu::Format::RGBA8Unorm,
                             .usage = gpu::TextureUsage::ColorAttachment | gpu::TextureUsage::CopySrc})
            .value();
    gpu::graph::RenderGraph graph{device};
    const gpu::graph::TextureRef ref =
        graph.import_texture("texture", texture, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc});
    ClearSubresource clear{.texture = ref, .mip_level = 1};
    graph.add_pass("Clear mip 1", clear);
    REQUIRE(graph.compile().has_value());
    const auto barrier = [&](ResourceState before, gpu::graph::TextureRange range) {
        return GraphBarrier{.kind = ResourceKind::Texture,
                            .resource = ref.index(),
                            .before = before,
                            .after = ResourceState::CopySrc,
                            .range = range};
    };
    CHECK(to_vector(graph.final_barriers()) ==
          std::vector<GraphBarrier>{
              barrier(ResourceState::Undefined, {.base_mip_level = 0}),
              barrier(ResourceState::ColorAttachment, {.base_mip_level = 1}),
              barrier(ResourceState::Undefined, {.base_mip_level = 2, .mip_level_count = 2}),
          });
    REQUIRE(graph.execute().has_value());
    REQUIRE(device.wait_idle().has_value());
}

TEST_CASE_FIXTURE(DeviceFixture, "Depth layers rendered by separate passes, read back") {
    struct ClearDepthLayer {
        gpu::graph::TextureRef texture;
        uint32_t layer = 0;
        void setup(gpu::graph::PassBuilder& builder) {
            builder.depth_attachment(
                {.texture = texture, .array_layer = layer, .clear_depth = 0.25f * static_cast<float>(layer)});
        }
        void execute(gpu::graph::PassContext& /*context*/) {}
    };
    gpu::Texture texture =
        device
            .create_texture({.extent = {.width = 16, .height = 16},
                             .array_layers = 4,
                             .format = gpu::Format::D32Float,
                             .usage = gpu::TextureUsage::DepthStencilAttachment | gpu::TextureUsage::CopySrc})
            .value();
    gpu::graph::RenderGraph graph{device};
    const gpu::graph::TextureRef ref = graph.import_texture(
        "cascades", texture, {.before = ResourceState::Undefined, .after = ResourceState::CopySrc});
    std::array<ClearDepthLayer, 4> passes{};
    for (uint32_t layer = 0; layer < passes.size(); ++layer) {
        passes[layer] = {.texture = ref, .layer = layer};
        graph.add_pass("Clear depth", passes[layer]);
    }
    const auto done = graph.execute();
    REQUIRE_MESSAGE(done.has_value(), bytee::tests::error_text(done));
    for (uint32_t layer = 0; layer < passes.size(); ++layer) {
        std::array<float, 16 * 16> values{};
        const auto downloaded = device.download(texture, std::as_writable_bytes(std::span{values}),
                                                {.region = {.base_array_layer = layer}});
        REQUIRE_MESSAGE(downloaded.has_value(), bytee::tests::error_text(downloaded));
        CHECK(std::ranges::all_of(values, [&](float v) { return v == 0.25f * static_cast<float>(layer); }));
    }
}
