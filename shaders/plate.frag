#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(buffer_reference, scalar) readonly buffer SceneUniform {
    mat4 view_proj;
    vec4 frustum[6];
    vec4 eye;
    vec4 offset_cut;
    vec4 bounds_z;
    vec4 footprint_xy;
    uvec4 mode_flags;
    vec4 toolpath_params;
};

layout(push_constant, scalar) uniform Push {
    uint64_t scene_bda;
    float plate_size;
    float z_offset;
} pc;

layout(location = 0) in vec2 v_xy;
layout(location = 0) out vec4 out_color;

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float grid_line(vec2 coord, float spacing, float width_px) {
    vec2 p = coord / spacing;
    vec2 g = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec2(1e-5));
    float d = min(g.x, g.y);
    return 1.0 - smoothstep(width_px - 0.5, width_px + 0.5, d);
}

void main() {
    SceneUniform scene = SceneUniform(pc.scene_bda);
    float size = pc.plate_size;
    float fits = scene.toolpath_params.w;

    // Dark textured PEI sheet base with studio overhead reflection falloff.
    vec2 c = (v_xy - vec2(size * 0.5)) / (size * 0.5);
    float radial = clamp(1.0 - dot(c, c) * 0.48, 0.0, 1.0);
    vec3 col = mix(vec3(0.015, 0.022, 0.032), vec3(0.028, 0.041, 0.056), radial);

    // Subtle specular gleam on the PEI surface from overhead studio key.
    vec3 v = normalize(scene.eye.xyz - vec3(v_xy, pc.z_offset));
    vec3 h = normalize(v + normalize(vec3(0.35, -0.45, 0.82)));
    float pei_spec = pow(max(h.z, 0.0), 22.0) * 0.028;
    col += vec3(0.55, 0.72, 0.90) * pei_spec;

    // 8mm minor grid + 32mm Bambu-style major divisions (8x8 across 256mm).
    float minor_g = grid_line(v_xy, 8.0, 0.85);
    float major_g = grid_line(v_xy, 32.0, 1.25);
    col = mix(col, vec3(0.042, 0.062, 0.084), minor_g * 0.55);
    col = mix(col, vec3(0.072, 0.112, 0.150), major_g * 0.85);

    // Subtle center crosshair at (128, 128).
    vec2 center_d = abs(v_xy - vec2(size * 0.5));
    vec2 fw = max(fwidth(v_xy), vec2(1e-4));
    float cross_arm = step(max(center_d.x, center_d.y), 10.0);
    float cross_px = min(center_d.x / fw.x, center_d.y / fw.y);
    float cross_mask = cross_arm * (1.0 - smoothstep(0.9, 1.9, cross_px));
    col = mix(col, vec3(0.18, 0.58, 0.74), cross_mask * 0.75);

    // Grounded soft contact shadow under the model's XY footprint on the plate.
    vec2 fp_center = scene.footprint_xy.xy;
    vec2 fp_half = max(scene.footprint_xy.zw, vec2(1.0));
    vec2 q = abs(v_xy - fp_center) - fp_half * 0.72;
    float sd_box = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    float shadow_soft = max(min(fp_half.x, fp_half.y) * 0.45, 8.0);
    float shadow = 1.0 - 0.52 * (1.0 - smoothstep(-shadow_soft * 0.3, shadow_soft, sd_box));
    col *= shadow;

    // Front-door chevron indicator centered near Y = 0 pointing +Y into the bed.
    vec2 fc = vec2(v_xy.x - size * 0.5, v_xy.y - 6.0);
    float chev_dist = abs(abs(fc.x) * 0.58 - (4.5 - fc.y));
    float chev_box = step(abs(fc.x), 9.0) * step(-2.0, fc.y) * step(fc.y, 5.5);
    float chev = chev_box * (1.0 - smoothstep(0.8, 1.8, chev_dist / max(fw.x, fw.y)));
    col = mix(col, vec3(0.22, 0.88, 1.05), chev * 0.92);

    // Crisp outer perimeter + colored X (red) and Y (mint) origin rails.
    float edge_x = min(v_xy.x, size - v_xy.x) / fw.x;
    float edge_y = min(v_xy.y, size - v_xy.y) / fw.y;
    float border = 1.0 - smoothstep(1.2, 2.4, min(edge_x, edge_y));
    vec3 border_col = mix(vec3(1.10, 0.16, 0.22), vec3(0.16, 0.44, 0.58), fits);
    col = mix(col, border_col, border);

    float x_axis = step(v_xy.x, 36.0) * (1.0 - smoothstep(1.4, 2.6, v_xy.y / fw.y));
    float y_axis = step(v_xy.y, 36.0) * (1.0 - smoothstep(1.4, 2.6, v_xy.x / fw.x));
    col = mix(col, vec3(1.05, 0.24, 0.28), x_axis);
    col = mix(col, vec3(0.20, 0.92, 0.52), y_axis);

    out_color = vec4(aces_tonemap(col), 0.97);
}
