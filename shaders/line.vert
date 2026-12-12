#version 450

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec4 in_color;

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 offset_cut; // xyz = translation offset, w = cut_z
} pc;

layout(location = 0) out vec4 v_color;
layout(location = 1) out float v_z;

void main() {
    vec3 world = in_pos + pc.offset_cut.xyz;
    v_color = in_color;
    v_z = world.z;
    gl_Position = pc.view_proj * vec4(world, 1.0);
}
