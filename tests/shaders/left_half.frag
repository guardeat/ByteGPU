#version 460
// The color on the left half of a target 64 pixels wide; nothing on the right.
layout(push_constant) uniform PushConstants {
    vec4 color;
} pc;

layout(location = 0) out vec4 out_color;

void main() {
    if (gl_FragCoord.x > 32.0) {
        discard;
    }
    out_color = pc.color;
}
