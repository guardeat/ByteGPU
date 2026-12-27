#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_scalar_block_layout : require
#include "bytee/bindless.glsl"
#include "view_ray.glsl"

// Compares a reference depth with a depth cube.
layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

void main() {
    out_color = vec4(vec3(bytee_sample_cube_shadow(pc.texture_index, pc.sampler_index, view_ray(in_uv), pc.reference)), 1.0);
}
