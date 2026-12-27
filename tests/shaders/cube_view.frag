#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_scalar_block_layout : require
#include "bytee/bindless.glsl"
#include "view_ray.glsl"

// What a camera inside a cube texture sees.
layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

void main() {
    out_color = bytee_sample_cube_lod(pc.texture_index, pc.sampler_index, view_ray(in_uv), pc.lod);
}
