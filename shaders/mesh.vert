#version 450

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 offset_cut; // xyz = translation offset, w = cut_z
    vec4 eye_mode;   // xyz = camera world pos, w = shade_mode (0=Solid, 1=Overhang, 2=Elevation)
    vec4 bounds_z;   // x = min_z, y = max_z, z = bed_threshold, w = winding_sign (+1/-1)
} pc;

layout(location = 0) out vec3 v_world;
layout(location = 1) out vec3 v_normal;

void main() {
    vec3 world = in_pos + pc.offset_cut.xyz;
    v_world = world;
    v_normal = normalize(in_normal) * pc.bounds_z.w;
    gl_Position = pc.view_proj * vec4(world, 1.0);
}
