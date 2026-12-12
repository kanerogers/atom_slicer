#version 450

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 offset_cut; // xyz = translation offset, w = cut_z
    vec4 eye_mode;   // xyz = camera world pos, w = shade_mode (0=Solid, 1=Overhang, 2=Elevation)
    vec4 bounds_z;   // x = min_z, y = max_z, z = bed_threshold, w = winding_sign (+1/-1)
} pc;

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;

layout(location = 0) out vec4 out_color;

vec3 elevation_ramp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.04, 0.19, 0.44); // deep cobalt
    vec3 c1 = vec3(0.11, 0.68, 0.85); // atom cyan
    vec3 c2 = vec3(0.16, 0.78, 0.45); // mint
    vec3 c3 = vec3(0.95, 0.62, 0.16); // warm amber
    if (t < 0.35) {
        return mix(c0, c1, t / 0.35);
    } else if (t < 0.72) {
        return mix(c1, c2, (t - 0.35) / 0.37);
    } else {
        return mix(c2, c3, (t - 0.72) / 0.28);
    }
}

void main() {
    float cut_z = pc.offset_cut.w;
    if (v_world.z > cut_z) {
        discard;
    }

    vec3 geom_n = normalize(v_normal);
    vec3 view_dir = normalize(pc.eye_mode.xyz - v_world);
    bool front = (pc.bounds_z.w > 0.0) ? gl_FrontFacing : !gl_FrontFacing;
    bool interior = !front && (cut_z < 1e5);
    vec3 n = front ? geom_n : -geom_n;

    // 3-point studio lighting anchored to camera & build plate hemisphere.
    vec3 world_up = vec3(0.0, 0.0, 1.0);
    vec3 cam_right = normalize(cross(view_dir, world_up) + vec3(1e-5, 0.0, 0.0));
    vec3 cam_up = normalize(cross(cam_right, view_dir));

    vec3 key_dir = normalize(view_dir * 0.70 + cam_right * 0.48 + cam_up * 0.56);
    vec3 fill_dir = normalize(view_dir * 0.30 - cam_right * 0.75 + cam_up * 0.25);

    float ndotl_key = max(dot(n, key_dir), 0.0);
    float ndotl_fill = max(dot(n, fill_dir), 0.0);
    float hemi = n.z * 0.5 + 0.5;

    vec3 half_vec = normalize(key_dir + view_dir);
    float spec = pow(max(dot(n, half_vec), 0.0), 42.0);
    float fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0);

    int mode = int(pc.eye_mode.w + 0.5);
    vec3 base;
    if (interior) {
        // Warm copper interior when cutaway reveals the inside of a shell.
        base = vec3(0.56, 0.24, 0.11);
    } else if (mode == 1) {
        // Overhang diagnostics: highlight downward slopes > 45 deg and > 60 deg.
        bool above_bed = v_world.z > pc.bounds_z.z;
        if (above_bed && geom_n.z < -0.8660254) {
            base = vec3(0.88, 0.12, 0.16); // > 60 deg coral-red
        } else if (above_bed && geom_n.z < -0.7071068) {
            base = vec3(0.92, 0.52, 0.09); // > 45 deg amber
        } else {
            base = vec3(0.14, 0.25, 0.34); // printable slope
        }
    } else if (mode == 2) {
        float span = max(pc.bounds_z.y - pc.bounds_z.x, 1e-3);
        float t = (v_world.z - pc.bounds_z.x) / span;
        base = elevation_ramp(t);
        // Subtle 5mm elevation contour bands.
        float band_p = v_world.z / 5.0;
        float band = 1.0 - smoothstep(0.6, 1.5, abs(fract(band_p - 0.5) - 0.5) / max(fwidth(band_p), 1e-4));
        base = mix(base, vec3(0.92, 0.97, 1.0), band * 0.18);
    } else {
        // Studio aerospace cyan-slate PLA filament finish.
        base = vec3(0.14, 0.48, 0.62);
    }

    vec3 ambient = mix(vec3(0.05, 0.07, 0.10), vec3(0.12, 0.17, 0.23), hemi);
    vec3 lit = base * (ambient * 1.35 + vec3(0.96, 0.98, 1.0) * (ndotl_key * 0.85) + vec3(0.45, 0.68, 0.90) * (ndotl_fill * 0.32));
    lit += vec3(0.75, 0.92, 1.0) * (spec * (interior ? 0.08 : 0.28));
    lit += vec3(0.18, 0.74, 0.90) * (fresnel * (interior ? 0.05 : 0.24));

    // Crisp glowing mint contour right on the active Z-cutaway edge.
    if (cut_z < 1e5) {
        float dz = abs(cut_z - v_world.z);
        float px = max(fwidth(v_world.z), 0.02);
        float cut_edge = 1.0 - smoothstep(px * 0.6, px * 2.2, dz);
        lit = mix(lit, vec3(0.32, 0.98, 0.66), cut_edge * 0.92);
    }

    out_color = vec4(lit, 1.0);
}
