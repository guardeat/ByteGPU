// ByteGPU bindless resources (architecture §7). Include with:
//   #extension GL_GOOGLE_include_directive : require
//   #include "bytee/bindless.glsl"
// Indices come from gpu::bindless_index(texture / sampler), usually through push constants.
#ifndef BYTEE_BINDLESS_GLSL
#define BYTEE_BINDLESS_GLSL

#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_shader_image_load_formatted : require // storage images without a format qualifier

// One descriptor set per resource kind, each with a single array at binding 0:
//   set 0: sampled textures, set 1: storage textures, set 2: samplers.
// Sampled textures have one declaration per view type: use the one matching the texture's dimension (2D, 2D array
// for textures with several layers, cube, 3D).
layout(set = 0, binding = 0) uniform texture2D bytee_textures_2d[];
layout(set = 0, binding = 0) uniform texture2DMS bytee_textures_2d_ms[]; // several samples: bytee_load_2d_ms()
layout(set = 0, binding = 0) uniform texture2DArray bytee_textures_2d_array[];
layout(set = 0, binding = 0) uniform texture3D bytee_textures_3d[];
layout(set = 0, binding = 0) uniform textureCube bytee_textures_cube[]; // sample with bytee_sample_cube*()
// Storage textures (set 1), read-write without a format qualifier (the texture's own format applies). Access them in
// the ShaderWrite state.
layout(set = 1, binding = 0) uniform image2D bytee_images_2d[];
layout(set = 1, binding = 0) uniform image2DArray bytee_images_2d_array[];
layout(set = 1, binding = 0) uniform image3D bytee_images_3d[];

layout(set = 2, binding = 0) uniform sampler bytee_samplers[];
// The same samplers declared for depth comparison: use with samplers created with SamplerDesc::compare (shadow maps).
layout(set = 2, binding = 0) uniform samplerShadow bytee_samplers_shadow[];

vec4 bytee_sample_2d(uint texture_index, uint sampler_index, vec2 uv) {
    return texture(sampler2D(bytee_textures_2d[nonuniformEXT(texture_index)], bytee_samplers[nonuniformEXT(sampler_index)]),
                   uv);
}

vec4 bytee_sample_2d_lod(uint texture_index, uint sampler_index, vec2 uv, float lod) {
    return textureLod(
        sampler2D(bytee_textures_2d[nonuniformEXT(texture_index)], bytee_samplers[nonuniformEXT(sampler_index)]), uv,
        lod);
}

vec4 bytee_sample_2d_array(uint texture_index, uint sampler_index, vec3 uv_layer) {
    return texture(
        sampler2DArray(bytee_textures_2d_array[nonuniformEXT(texture_index)], bytee_samplers[nonuniformEXT(sampler_index)]),
        uv_layer);
}

// Depth comparison (shadow maps): returns the filtered comparison result in [0, 1]. `uv_reference.z` is the
// reference depth. Needs a sampler created with SamplerDesc::compare.
float bytee_sample_2d_shadow(uint texture_index, uint sampler_index, vec3 uv_reference) {
    return texture(sampler2DShadow(bytee_textures_2d[nonuniformEXT(texture_index)],
                                   bytee_samplers_shadow[nonuniformEXT(sampler_index)]),
                   uv_reference);
}

// The same for one layer of a depth array (shadow cascades). Reads mip 0 without implicit derivatives, so the layer may
// change from pixel to pixel and any shader stage can call it.
float bytee_sample_2d_array_shadow(uint texture_index, uint sampler_index, vec2 uv, uint layer, float reference) {
    return textureGrad(sampler2DArrayShadow(bytee_textures_2d_array[nonuniformEXT(texture_index)],
                                            bytee_samplers_shadow[nonuniformEXT(sampler_index)]),
                       vec4(uv, float(layer), reference), vec2(0.0), vec2(0.0));
}

// Cube textures, by direction in ByteGPU's right-handed world (any length). The hardware lookup is left-handed: it
// would mirror the faces, so the direction is converted here (faces: gpu::CubeFace).
vec3 bytee_cube_lookup(vec3 direction) {
    return vec3(direction.xy, -direction.z);
}

vec4 bytee_sample_cube(uint texture_index, uint sampler_index, vec3 direction) {
    return texture(samplerCube(bytee_textures_cube[nonuniformEXT(texture_index)],
                               bytee_samplers[nonuniformEXT(sampler_index)]),
                   bytee_cube_lookup(direction));
}

vec4 bytee_sample_cube_lod(uint texture_index, uint sampler_index, vec3 direction, float lod) {
    return textureLod(samplerCube(bytee_textures_cube[nonuniformEXT(texture_index)],
                                  bytee_samplers[nonuniformEXT(sampler_index)]),
                      bytee_cube_lookup(direction), lod);
}

// Depth comparison in a cube (shadows of point lights), mip 0. `reference` is a depth as the face's projection stored it.
float bytee_sample_cube_shadow(uint texture_index, uint sampler_index, vec3 direction, float reference) {
    return textureGrad(samplerCubeShadow(bytee_textures_cube[nonuniformEXT(texture_index)],
                                         bytee_samplers_shadow[nonuniformEXT(sampler_index)]),
                       vec4(bytee_cube_lookup(direction), reference), vec3(0.0), vec3(0.0));
}

// One sample of a multisampled texture.
vec4 bytee_load_2d_ms(uint texture_index, ivec2 texel, int sample_index) {
    return texelFetch(bytee_textures_2d_ms[nonuniformEXT(texture_index)], texel, sample_index);
}

vec4 bytee_image_load_2d(uint texture_index, ivec2 texel) {
    return imageLoad(bytee_images_2d[nonuniformEXT(texture_index)], texel);
}

void bytee_image_store_2d(uint texture_index, ivec2 texel, vec4 value) {
    imageStore(bytee_images_2d[nonuniformEXT(texture_index)], texel, value);
}

void bytee_image_store_3d(uint texture_index, ivec3 texel, vec4 value) {
    imageStore(bytee_images_3d[nonuniformEXT(texture_index)], texel, value);
}

vec4 bytee_sample_3d(uint texture_index, uint sampler_index, vec3 uvw) {
    return texture(sampler3D(bytee_textures_3d[nonuniformEXT(texture_index)], bytee_samplers[nonuniformEXT(sampler_index)]),
                   uvw);
}

#endif
