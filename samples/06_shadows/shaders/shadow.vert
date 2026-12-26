#version 460
#extension GL_GOOGLE_include_directive : require
#include "shadows.glsl"

// Boxes as the sun sees them, into one cascade.
void main() {
    vec3 position;
    vec3 normal;
    cube_vertex(gl_VertexIndex, position, normal);
    const Box box = pc.boxes.boxes[gl_InstanceIndex];
    gl_Position = pc.frame.cascades[pc.cascade].world_to_shadow * vec4(box.center + position * box.half_size, 1.0);
}
