#version 450

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 params; // x = fits_plate (1.0 or 0.0), y = plate_size (256.0), z = z_offset, w = unused
} pc;

layout(location = 0) in vec2 v_xy;
layout(location = 0) out vec4 out_color;

float grid_line(vec2 coord, float spacing, float width_px) {
    vec2 p = coord / spacing;
    vec2 g = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec2(1e-5));
    float d = min(g.x, g.y);
    return 1.0 - smoothstep(width_px - 0.5, width_px + 0.5, d);
}

void main() {
    float size = pc.params.y;
    float fits = pc.params.x;

    // Subtle textured dark PEI plate base with gentle radial highlight.
    vec2 c = (v_xy - vec2(size * 0.5)) / (size * 0.5);
    float radial = clamp(1.0 - dot(c, c) * 0.45, 0.0, 1.0);
    vec3 col = mix(vec3(0.016, 0.023, 0.032), vec3(0.025, 0.036, 0.049), radial);

    // 10mm minor grid + 32mm Bambu-style major divisions (8x8 across 256mm).
    float minor_g = grid_line(v_xy, 8.0, 0.85);
    float major_g = grid_line(v_xy, 32.0, 1.25);
    col = mix(col, vec3(0.036, 0.052, 0.070), minor_g * 0.55);
    col = mix(col, vec3(0.062, 0.095, 0.128), major_g * 0.85);

    // Subtle center crosshair at (128, 128).
    vec2 center_d = abs(v_xy - vec2(size * 0.5));
    vec2 fw = max(fwidth(v_xy), vec2(1e-4));
    float cross_arm = step(max(center_d.x, center_d.y), 10.0);
    float cross_px = min(center_d.x / fw.x, center_d.y / fw.y);
    float cross_mask = cross_arm * (1.0 - smoothstep(0.9, 1.9, cross_px));
    col = mix(col, vec3(0.14, 0.46, 0.58), cross_mask * 0.75);

    // Front-door chevron indicator centered near Y = 0 pointing +Y into the bed.
    vec2 fc = vec2(v_xy.x - size * 0.5, v_xy.y - 6.0);
    float chev_dist = abs(abs(fc.x) * 0.58 - (4.5 - fc.y));
    float chev_box = step(abs(fc.x), 9.0) * step(-2.0, fc.y) * step(fc.y, 5.5);
    float chev = chev_box * (1.0 - smoothstep(0.8, 1.8, chev_dist / max(fw.x, fw.y)));
    col = mix(col, vec3(0.18, 0.72, 0.86), chev * 0.9);

    // Crisp outer border + subtle X (red) and Y (mint) origin rails.
    float edge_x = min(v_xy.x, size - v_xy.x) / fw.x;
    float edge_y = min(v_xy.y, size - v_xy.y) / fw.y;
    float border = 1.0 - smoothstep(1.2, 2.4, min(edge_x, edge_y));
    vec3 border_col = mix(vec3(0.85, 0.14, 0.18), vec3(0.14, 0.36, 0.48), fits);
    col = mix(col, border_col, border);

    float x_axis = step(v_xy.x, 36.0) * (1.0 - smoothstep(1.4, 2.6, v_xy.y / fw.y));
    float y_axis = step(v_xy.y, 36.0) * (1.0 - smoothstep(1.4, 2.6, v_xy.x / fw.x));
    col = mix(col, vec3(0.85, 0.22, 0.25), x_axis);
    col = mix(col, vec3(0.18, 0.76, 0.45), y_axis);

    out_color = vec4(col, 0.96);
}
