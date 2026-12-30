#version 460
#extension GL_GOOGLE_include_directive : require
#include "bytee/bindless.glsl"

layout(push_constant) uniform PushConstants {
    uint texture_index;
    int sample_count;
} pc;

layout(location = 0) out vec4 out_color;

void main() {
    out_color = vec4(0.0);
    for (int i = 0; i < pc.sample_count; ++i) {
        out_color += bytee_load_2d_ms(pc.texture_index, ivec2(gl_FragCoord.xy), i) / float(pc.sample_count);
    }
}
