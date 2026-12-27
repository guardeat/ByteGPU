// A square view of 90 degrees for the cube tests (rhi::CubeFaceAxes or any other camera).
layout(push_constant, scalar) uniform PushConstants {
    vec3 forward;
    vec3 right;
    vec3 up;
    uint texture_index;
    uint sampler_index;
    float lod;       // cube_view.frag
    float reference; // cube_shadow.frag
} pc;

// World direction through a pixel; uv (0, 0) is the top-left of the target.
vec3 view_ray(vec2 uv) {
    return pc.forward + pc.right * (uv.x * 2.0 - 1.0) + pc.up * (1.0 - uv.y * 2.0);
}
