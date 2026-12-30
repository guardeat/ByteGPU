// Uses one texture twice in a render graph pass (programmer error: one state per resource per pass). CTest checks
// the assert. Needs a GPU.

#include <bytee/gpu/graph/render_graph.hpp>
#include <bytee/gpu/instance_factory.hpp>

namespace core = bytee::core;
namespace gpu = bytee::gpu;

namespace {

class ReadAndWritePass {
public:
    void setup(gpu::graph::PassBuilder& builder) {
        const gpu::graph::TextureRef texture =
            builder.create_texture("texture", {.extent = {.width = 4, .height = 4}, .format = gpu::Format::RGBA8Unorm});
        builder.write(texture);
        builder.read(texture); // second use in the same pass
    }
    void execute(gpu::graph::PassContext& /*context*/) {}
};

} // namespace

int main() {
    core::ConsoleLogSink sink;
    core::Logger logger{sink};
    const gpu::InstanceFactory factory{logger};

    gpu::Instance instance = factory.create_instance({}).value();
    gpu::Device device = instance.create_device({}).value();
    gpu::graph::RenderGraph graph{device};
    ReadAndWritePass pass;
    graph.add_pass("Read and write", pass);
    return 0;
}
