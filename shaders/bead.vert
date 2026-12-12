#version 450

// Per-instance G-code extrusion segment (40 bytes).
layout(location = 0) in vec3 in_a;
layout(location = 1) in vec3 in_b;
layout(location = 2) in uint in_layer;
layout(location = 3) in uint in_feature;
layout(location = 4) in float in_feedrate;
layout(location = 5) in float in_height;

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 eye_mode;     // xyz = camera world pos, w = color_mode (0=Feature, 1=Height, 2=Speed)
    vec4 layer_params; // x = max_layer, y = total_layers, z = min_feed, w = max_feed
} pc;

layout(location = 0) out vec3 v_world;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec3 v_color;
layout(location = 3) out float v_active;

vec3 feature_color(uint feat) {
    if (feat == 0u) return vec3(0.12, 0.74, 0.94); // Outer wall (CYAN)
    if (feat == 1u) return vec3(0.06, 0.42, 0.56); // Inner wall (TEAL)
    if (feat == 2u) return vec3(0.95, 0.58, 0.14); // Infill (AMBER)
    if (feat == 3u) return vec3(0.16, 0.78, 0.46); // Top / bottom (MINT)
    if (feat == 4u) return vec3(0.52, 0.30, 0.92); // Support (VIOLET)
    if (feat == 5u) return vec3(0.24, 0.34, 0.46); // Skirt / brim (MUTED)
    if (feat == 6u) return vec3(0.96, 0.34, 0.18); // Bridge (CORAL)
    return vec3(0.22, 0.62, 0.80);                 // Other extrusion
}

vec3 elevation_ramp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.05, 0.22, 0.48);
    vec3 c1 = vec3(0.12, 0.74, 0.94);
    vec3 c2 = vec3(0.16, 0.78, 0.46);
    vec3 c3 = vec3(0.96, 0.62, 0.16);
    if (t < 0.35) return mix(c0, c1, t / 0.35);
    if (t < 0.72) return mix(c1, c2, (t - 0.35) / 0.37);
    return mix(c2, c3, (t - 0.72) / 0.28);
}

vec3 speed_ramp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.10, 0.58, 0.90);
    vec3 c1 = vec3(0.16, 0.78, 0.46);
    vec3 c2 = vec3(0.96, 0.62, 0.16);
    vec3 c3 = vec3(0.92, 0.18, 0.22);
    if (t < 0.45) return mix(c0, c1, t / 0.45);
    if (t < 0.80) return mix(c1, c2, (t - 0.45) / 0.35);
    return mix(c2, c3, (t - 0.80) / 0.20);
}

void main() {
    // 6-sided stadium-profile extruded filament bead: 6 quads = 36 vertices.
    // Profile coordinates (sx in [-1, 1] across width, sz in [-1, 0] below nozzle Z).
    const vec2 prof[6] = vec2[](
        vec2(-0.55,  0.00), // 0: top-left
        vec2( 0.55,  0.00), // 1: top-right
        vec2( 1.00, -0.50), // 2: mid-right
        vec2( 0.55, -1.00), // 3: bot-right
        vec2(-0.55, -1.00), // 4: bot-left
        vec2(-1.00, -0.50)  // 5: mid-left
    );
    const vec2 pnorm[6] = vec2[](
        vec2( 0.00,  1.00), // top
        vec2( 0.74,  0.67), // upper-right
        vec2( 0.74, -0.67), // lower-right
        vec2( 0.00, -1.00), // bottom
        vec2(-0.74, -0.67), // lower-left
        vec2(-0.74,  0.67)  // upper-left
    );

    uint quad_idx = uint(gl_VertexIndex) / 6u;
    uint corner = uint(gl_VertexIndex) % 6u;

    uint p0 = quad_idx;
    uint p1 = (quad_idx + 1u) % 6u;

    // Two triangles per quad: (a,p0)-(b,p0)-(b,p1), (a,p0)-(b,p1)-(a,p1)
    bool end_b = (corner == 1u || corner == 2u || corner == 4u);
    uint pidx = (corner == 0u || corner == 1u || corner == 3u) ? p0 : p1;

    vec3 seg = in_b - in_a;
    float len = length(seg);
    vec3 dir = (len > 1e-5) ? (seg / len) : vec3(1.0, 0.0, 0.0);
    vec3 up = vec3(0.0, 0.0, 1.0);
    vec3 side = cross(dir, up);
    float slen = length(side);
    side = (slen > 1e-4) ? (side / slen) : vec3(1.0, 0.0, 0.0);
    up = normalize(cross(side, dir));

    float half_w = 0.22; // ~0.44mm nozzle extrusion line width
    float bead_h = clamp(in_height, 0.08, 0.45);
    // Slight end extension closes miters cleanly at corners.
    vec3 anchor = end_b ? (in_b + dir * (half_w * 0.42)) : (in_a - dir * (half_w * 0.42));
    vec2 p = prof[pidx];
    vec3 world = anchor + side * (p.x * half_w) + up * (p.y * bead_h);
    vec2 pn = pnorm[quad_idx];
    vec3 normal = normalize(side * pn.x + up * pn.y);

    int mode = int(pc.eye_mode.w + 0.5);
    vec3 col;
    if (mode == 1) {
        float denom = max(pc.layer_params.y - 1.0, 1.0);
        col = elevation_ramp(float(in_layer) / denom);
    } else if (mode == 2) {
        float span = max(pc.layer_params.w - pc.layer_params.z, 1.0);
        col = speed_ramp((in_feedrate - pc.layer_params.z) / span);
    } else {
        col = feature_color(in_feature);
    }

    float max_l = pc.layer_params.x;
    bool is_top = (float(in_layer) >= max_l - 0.5);
    float depth_fade = (max_l > 0.5 && !is_top) ? mix(0.68, 0.94, float(in_layer) / max_l) : 1.0;

    v_world = world;
    v_normal = normal;
    v_color = col * depth_fade;
    v_active = is_top ? 1.0 : 0.0;
    gl_Position = pc.view_proj * vec4(world, 1.0);
}
