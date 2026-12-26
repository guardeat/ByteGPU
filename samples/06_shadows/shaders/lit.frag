#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require // textureSize without a sampler
#include "bytee/bindless.glsl"
#include "shadows.glsl"

layout(location = 0) in vec3 in_world_position;
layout(location = 1) flat in vec3 in_normal;
layout(location = 2) flat in vec3 in_color;
layout(location = 0) out vec4 out_color;

// How much of the sun one cascade lets through: a 3x3 tent of filtered comparisons, about two texels to each side.
float sample_cascade(uint index, float n_dot_l) {
    const Cascade cascade = pc.frame.cascades[index];
    // Step off the surface, more at grazing angles, so it does not shadow itself.
    const vec3 position = in_world_position + in_normal * cascade.texel_size * (2.0 - n_dot_l);
    const vec3 shadow = (cascade.world_to_shadow * vec4(position, 1.0)).xyz;
    const vec2 uv = vec2(shadow.x * 0.5 + 0.5, 0.5 - shadow.y * 0.5); // clip space is Y-up, uv is Y-down
    const vec2 texel = 1.0 / vec2(textureSize(bytee_textures_2d_array[pc.shadow_map], 0).xy);
    float lit = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const float weight = float((2 - abs(x)) * (2 - abs(y))) / 16.0;
            lit += weight * bytee_sample_2d_array_shadow(pc.shadow_map, pc.shadow_sampler, uv + vec2(x, y) * texel,
                                                         index, shadow.z);
        }
    }
    return lit;
}

void main() {
    const float n_dot_l = dot(in_normal, pc.frame.to_sun);
    const float view_distance = dot(in_world_position - pc.frame.camera_position, pc.frame.camera_forward);
    uint cascade = 0;
    while (cascade < k_cascade_count && view_distance >= pc.frame.cascades[cascade].end) {
        ++cascade;
    }

    // Surfaces facing away are dark without asking the shadow map; beyond the last cascade there are no shadows.
    float visibility = n_dot_l > 0.0 ? 1.0 : 0.0;
    if (n_dot_l > 0.0 && cascade < k_cascade_count) {
        visibility = sample_cascade(cascade, n_dot_l);
        const Cascade slice = pc.frame.cascades[cascade];
        const float blend = clamp((view_distance - slice.blend_start) / (slice.end - slice.blend_start), 0.0, 1.0);
        if (blend > 0.0) {
            const float next = cascade + 1 < k_cascade_count ? sample_cascade(cascade + 1, n_dot_l) : 1.0;
            visibility = mix(visibility, next, blend);
        }
    }
    if (pc.frame.view == k_view_sun_visibility) {
        out_color = vec4(vec3(visibility), 1.0);
        return;
    }

    vec3 albedo = in_color;
    if (pc.frame.view == k_view_cascades && cascade < k_cascade_count) {
        const vec3 k_tints[k_cascade_count] =
            vec3[](vec3(1.0, 0.3, 0.3), vec3(0.3, 1.0, 0.3), vec3(0.35, 0.45, 1.0), vec3(1.0, 0.9, 0.25));
        albedo = mix(vec3(0.4), albedo, 0.3) * k_tints[cascade];
    }
    const vec3 sun = vec3(1.0, 0.95, 0.85) * max(n_dot_l, 0.0) * visibility;
    const vec3 ambient = pc.frame.sky * 0.35 * (0.5 + 0.5 * in_normal.y);
    const float fog = 1.0 - exp(-length(in_world_position - pc.frame.camera_position) * 0.006);
    out_color = vec4(mix(albedo * (sun + ambient), pc.frame.sky, fog), 1.0);
}
