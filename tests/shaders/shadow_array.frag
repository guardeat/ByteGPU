#version 460
#extension GL_GOOGLE_include_directive : require
#include "bytee/bindless.glsl"

// Compares one reference depth with layers 0, 1 and 2 of a depth array: one color channel per layer.
layout(push_constant) uniform PushConstants {
    uint texture_index;
    uint sampler_index;
    float reference;
} pc;

layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

void main() {
    out_color = vec4(0.0, 0.0, 0.0, 1.0);
    for (uint layer = 0; layer < 3; ++layer) {
        out_color[layer] =
            bytee_sample_2d_array_shadow(pc.texture_index, pc.sampler_index, in_uv, layer, pc.reference);
    }
}
