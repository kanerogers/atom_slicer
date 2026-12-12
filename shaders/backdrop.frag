#version 450

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 centered = v_uv - vec2(0.5, 0.44);
    float vignette = clamp(1.0 - dot(centered, centered) * 1.45, 0.0, 1.0);
    vec3 top_col = vec3(0.011, 0.016, 0.024);
    vec3 bot_col = vec3(0.018, 0.026, 0.038);
    vec3 glow_col = vec3(0.024, 0.044, 0.062);
    vec3 col = mix(top_col, bot_col, clamp(v_uv.y, 0.0, 1.0));
    col = mix(col, glow_col, vignette * 0.65);
    out_color = vec4(col, 1.0);
}
