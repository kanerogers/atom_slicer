#version 450

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 offset_cut; // xyz = translation offset, w = cut_z
} pc;

layout(location = 0) in vec4 v_color;
layout(location = 1) in float v_z;

layout(location = 0) out vec4 out_color;

void main() {
    if (v_z > pc.offset_cut.w) {
        discard;
    }
    out_color = v_color;
}
