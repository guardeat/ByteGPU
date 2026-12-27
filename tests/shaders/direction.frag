#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_scalar_block_layout : require
#include "view_ray.glsl"

// The normalized world direction as a color.
layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

void main() {
    out_color = vec4(normalize(view_ray(in_uv)) * 0.5 + 0.5, 1.0);
}
