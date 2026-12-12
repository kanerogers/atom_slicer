#version 450

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 eye_mode;
    vec4 layer_params;
} pc;

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec3 v_color;
layout(location = 3) in float v_active;

layout(location = 0) out vec4 out_color;

void main() {
    vec3 n = normalize(v_normal);
    vec3 view_dir = normalize(pc.eye_mode.xyz - v_world);
    vec3 key_dir = normalize(vec3(0.45, -0.55, 0.72));
    vec3 fill_dir = normalize(vec3(-0.65, 0.40, 0.35));

    float key = max(dot(n, key_dir), 0.0);
    float fill = max(dot(n, fill_dir), 0.0);
    vec3 half_vec = normalize(key_dir + view_dir);
    float spec = pow(max(dot(n, half_vec), 0.0), 32.0);

    vec3 base = mix(v_color, mix(v_color, vec3(0.96, 0.99, 1.0), 0.36), v_active);
    vec3 lit = base * (0.24 + 0.72 * key + 0.24 * fill) + vec3(0.85, 0.94, 1.0) * (spec * 0.26);
    out_color = vec4(lit, 1.0);
}
