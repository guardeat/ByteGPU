// Shared by the 06_shadows shaders: frame data and box geometry.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require

const uint k_cascade_count = 4;

const uint k_view_lit = 0;
const uint k_view_sun_visibility = 1;
const uint k_view_cascades = 2;

struct Cascade {
    mat4 world_to_shadow;
    float blend_start; // distances along the view direction
    float end;
    float texel_size; // meters
};

struct Box {
    vec3 center;
    vec3 half_size;
    vec3 color;
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Frame {
    mat4 view_projection;
    Cascade cascades[k_cascade_count];
    vec3 camera_position;
    vec3 camera_forward;
    vec3 to_sun;
    vec3 sky;
    uint view;
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Boxes {
    Box boxes[];
};

layout(push_constant) uniform PushConstants {
    Frame frame;
    Boxes boxes;
    uint cascade; // shadow pass: the one being rendered
    uint shadow_map;
    uint shadow_sampler;
} pc;

// Vertex 0-35 of a cube with corners at +-1, two counter-clockwise triangles per face.
void cube_vertex(uint index, out vec3 position, out vec3 normal) {
    const vec2 k_corners[6] =
        vec2[](vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, -1), vec2(1, 1), vec2(-1, 1));
    const uint face = index / 6;
    const uint axis = face / 2;
    const float side = (face & 1u) == 0u ? 1.0 : -1.0;
    const vec2 corner = k_corners[index % 6];
    normal = vec3(0.0);
    normal[axis] = side;
    position = normal;
    position[(axis + 1) % 3] = corner.x * side; // mirrored on the negative side: keeps the winding
    position[(axis + 2) % 3] = corner.y;
}
