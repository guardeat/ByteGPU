#version 460
#extension GL_GOOGLE_include_directive : require
#include "shadows.glsl"

layout(location = 0) out vec3 out_world_position;
layout(location = 1) flat out vec3 out_normal;
layout(location = 2) flat out vec3 out_color;

void main() {
    vec3 position;
    cube_vertex(gl_VertexIndex, position, out_normal);
    const Box box = pc.boxes.boxes[gl_InstanceIndex];
    out_world_position = box.center + position * box.half_size;
    out_color = box.color;
    gl_Position = pc.frame.view_projection * vec4(out_world_position, 1.0);
}
