#version 460
#extension GL_EXT_mesh_shader : require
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

struct GpuSegment {
    vec3 a;
    vec3 b;
    uint layer;
    uint packed_feat_width;
    float feedrate;
    float height;
};

layout(buffer_reference, scalar) readonly buffer SegmentBuffer {
    GpuSegment items[];
};

layout(push_constant, scalar) uniform Push {
    uint64_t scene_bda;
    uint64_t clusters_bda;
    uint64_t segments_bda;
    uint cluster_count;
    uint _pad;
} pc;

layout(location = 0) in vec3 v_world;
layout(location = 1) perprimitiveEXT flat in uint p_seg_idx;

layout(location = 0) out vec4 out_color;

const float PI = 3.14159265359;

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 feature_color(uint feat) {
    if (feat == 0u) return vec3(0.11, 0.66, 0.88); // Outer wall (CYAN)
    if (feat == 1u) return vec3(0.05, 0.38, 0.54); // Inner wall (TEAL)
    if (feat == 2u) return vec3(0.92, 0.54, 0.12); // Infill (AMBER)
    if (feat == 3u) return vec3(0.14, 0.76, 0.44); // Top / bottom (MINT)
    if (feat == 4u) return vec3(0.50, 0.28, 0.90); // Support (VIOLET)
    if (feat == 5u) return vec3(0.24, 0.34, 0.46); // Skirt / brim (MUTED)
    if (feat == 6u) return vec3(0.94, 0.30, 0.16); // Bridge (CORAL)
    return vec3(0.18, 0.58, 0.78);                 // Other extrusion
}

vec3 elevation_ramp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.05, 0.20, 0.46);
    vec3 c1 = vec3(0.11, 0.68, 0.88);
    vec3 c2 = vec3(0.14, 0.76, 0.44);
    vec3 c3 = vec3(0.95, 0.58, 0.14);
    if (t < 0.35) return mix(c0, c1, t / 0.35);
    if (t < 0.72) return mix(c1, c2, (t - 0.35) / 0.37);
    return mix(c2, c3, (t - 0.72) / 0.28);
}

vec3 speed_ramp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.09, 0.54, 0.88);
    vec3 c1 = vec3(0.14, 0.76, 0.44);
    vec3 c2 = vec3(0.95, 0.58, 0.14);
    vec3 c3 = vec3(0.90, 0.14, 0.20);
    if (t < 0.45) return mix(c0, c1, t / 0.45);
    if (t < 0.80) return mix(c1, c2, (t - 0.45) / 0.35);
    return mix(c2, c3, (t - 0.80) / 0.20);
}

float d_ggx(float ndoth, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

float g_schlick_ggx(float ndotv, float rough) {
    float r = rough + 1.0;
    float k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 eval_light(vec3 n, vec3 v, vec3 l, vec3 albedo, float rough, vec3 radiance) {
    float ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) return vec3(0.0);
    float ndotv = max(dot(n, v), 1e-4);
    vec3 h = normalize(v + l);
    float ndoth = max(dot(n, h), 0.0);
    float hdotv = max(dot(h, v), 0.0);

    vec3 f0 = vec3(0.045);
    float d = d_ggx(ndoth, rough);
    float g = g_schlick_ggx(ndotv, rough) * g_schlick_ggx(ndotl, rough);
    vec3 f = fresnel_schlick(hdotv, f0);
    vec3 spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    return ((vec3(1.0) - f) * albedo / PI + spec) * radiance * ndotl;
}

// Closed-form exact analytical ray intersection with unit capsule along X in [-L, +L], radius 1.
bool intersect_unit_capsule(vec3 ro, vec3 rd, float half_l, out float t_hit, out vec3 n_s) {
    float a = rd.y * rd.y + rd.z * rd.z;
    float b = ro.y * rd.y + ro.z * rd.z;
    float c = ro.y * ro.y + ro.z * ro.z - 1.0;

    float cap_x = (ro.x < 0.0) ? -half_l : half_l;

    if (a > 1e-7) {
        float disc = b * b - a * c;
        if (disc < 0.0) {
            return false;
        }
        float t_cyl = (-b - sqrt(disc)) / a;
        float x_cyl = ro.x + t_cyl * rd.x;
        if (t_cyl > 0.0 && abs(x_cyl) <= half_l) {
            vec3 p = ro + t_cyl * rd;
            t_hit = t_cyl;
            n_s = vec3(0.0, p.y, p.z);
            return true;
        }
        cap_x = (x_cyl < 0.0) ? -half_l : half_l;
    }

    // Ray hits (or misses) the closer hemispherical end-cap centered at (cap_x, 0, 0).
    vec3 oc = ro - vec3(cap_x, 0.0, 0.0);
    float bs = dot(oc, rd);
    float cs = dot(oc, oc) - 1.0;
    float ds = bs * bs - cs;
    if (ds < 0.0) {
        return false;
    }
    float t_sph = -bs - sqrt(ds);
    if (t_sph <= 0.0) {
        return false;
    }
    vec3 p = ro + t_sph * rd;
    t_hit = t_sph;
    n_s = p - vec3(cap_x, 0.0, 0.0);
    return true;
}

void main() {
    SceneUniform scene = SceneUniform(pc.scene_bda);
    GpuSegment s = SegmentBuffer(pc.segments_bda).items[p_seg_idx];

    float width_mm = float((s.packed_feat_width >> 8u) & 0xFFFFu) * 0.001;
    uint feat = s.packed_feat_width & 0xFFu;
    float rx = clamp(width_mm * 0.5, 0.14, 0.45);
    float rz = clamp(s.height * 0.56, 0.045, 0.26);

    vec3 seg = s.b - s.a;
    float len = length(seg);
    vec3 u = (len > 1e-5) ? (seg / len) : vec3(1.0, 0.0, 0.0);
    vec3 v_ax = cross(vec3(0.0, 0.0, 1.0), u);
    float vlen = length(v_ax);
    v_ax = (vlen > 1e-4) ? (v_ax / vlen) : vec3(0.0, 1.0, 0.0);
    vec3 w_ax = normalize(cross(u, v_ax));
    vec3 mid = 0.5 * (s.a + s.b) - w_ax * rz;

    vec3 eye = scene.eye.xyz;
    vec3 ray_dir = normalize(v_world - eye);
    vec3 rel_eye = eye - mid;

    // Transform world ray into stretched unit-capsule space (rx, rx, rz -> 1, 1, 1).
    vec3 ro = vec3(dot(rel_eye, u) / rx, dot(rel_eye, v_ax) / rx, dot(rel_eye, w_ax) / rz);
    vec3 rd_raw = vec3(dot(ray_dir, u) / rx, dot(ray_dir, v_ax) / rx, dot(ray_dir, w_ax) / rz);
    float rd_len = length(rd_raw);
    vec3 rd = rd_raw / max(rd_len, 1e-6);
    float half_l = (len * 0.5) / rx;

    float t_s;
    vec3 n_s;
    if (!intersect_unit_capsule(ro, rd, half_l, t_s, n_s)) {
        discard;
    }

    float t_world = t_s / rd_len;
    vec3 p_hit = eye + ray_dir * t_world;

    // Exact perspective depth for seamless corner joints and crisp layer stacking!
    vec4 clip = scene.view_proj * vec4(p_hit, 1.0);
    gl_FragDepth = clamp(clip.z / clip.w, 0.0, 1.0);

    // Exact analytical world normal via inverse-transpose of the capsule stretch.
    vec3 n_local = normalize(vec3(n_s.x / rx, n_s.y / rx, n_s.z / rz));
    vec3 n_detail = normalize(u * n_local.x + v_ax * n_local.y + w_ax * n_local.z);
    // Smooth macro normal: stacked vertical walls (|n_s.z| <= 0.89) stay uniform horizontal
    // without hard-threshold moire, while true top faces (|n_s.z| -> 1) blend smoothly to +/-Z.
    vec3 n_horiz = normalize(vec3(n_s.x, n_s.y, 0.0) + vec3(0.0, 0.0, 1e-4));
    float top_blend = smoothstep(0.89, 0.99, abs(n_s.z));
    vec3 n_macro_local = normalize(mix(n_horiz, vec3(0.0, 0.0, sign(n_s.z)), top_blend));
    vec3 n_macro = normalize(u * n_macro_local.x + v_ax * n_macro_local.y + w_ax * n_macro_local.z);

    // Analytical screen-space pixels per layer height (scene.eye.w = 2*tan(fov/2)/viewport_h).
    float world_px = max(t_world * scene.eye.w, 1e-5);
    float px_per_layer = (s.height) / world_px;
    float detail_aa = smoothstep(1.8, 5.0, px_per_layer);
    vec3 n = normalize(mix(n_macro, n_detail, detail_aa));
    vec3 view_dir = -ray_dir;

    uint color_mode = scene.mode_flags.x;
    vec3 albedo;
    if (color_mode == 1u) {
        float denom = max(scene.toolpath_params.x - 1.0, 1.0);
        albedo = elevation_ramp(float(s.layer) / denom);
    } else if (color_mode == 2u) {
        float span = max(scene.toolpath_params.z - scene.toolpath_params.y, 1.0);
        albedo = speed_ramp((s.feedrate - scene.toolpath_params.y) / span);
    } else {
        albedo = feature_color(feat);
    }

    uint max_l = scene.mode_flags.w;
    bool is_top = (s.layer == max_l);
    if (is_top) {
        albedo = mix(albedo, vec3(0.95, 0.99, 1.0), 0.28);
    } else if (max_l > 0u) {
        float depth_fade = mix(0.76, 0.96, float(s.layer) / float(max_l));
        albedo *= depth_fade;
    }

    // Analytical inter-layer crease AO, pre-filtered smoothly as layers shrink sub-pixel.
    float raw_groove_ao = mix(0.46, 1.0, smoothstep(-0.85, 0.25, n_s.z));
    float groove_ao = mix(0.86, raw_groove_ao, detail_aa);
    float bed_ao = mix(0.70, 1.0, smoothstep(0.0, 3.0, max(p_hit.z, 0.0)));

    vec3 key_l = normalize(vec3(0.45, -0.52, 0.72));
    vec3 fill_l = normalize(vec3(-0.68, 0.42, 0.45));
    vec3 rim_l = normalize(vec3(-0.25, 0.65, 0.70));
    float base_rough = is_top ? 0.26 : 0.34;
    float rough = mix(0.50, base_rough, detail_aa);

    vec3 lo = vec3(0.0);
    lo += eval_light(n, view_dir, key_l, albedo, rough, vec3(2.30, 2.35, 2.40));
    lo += eval_light(n, view_dir, fill_l, albedo, rough, vec3(0.55, 0.78, 1.02));
    lo += eval_light(n, view_dir, rim_l, albedo, rough, vec3(0.38, 0.85, 1.05));

    float hemi = n.z * 0.5 + 0.5;
    vec3 env_diff = mix(vec3(0.05, 0.07, 0.10), vec3(0.15, 0.22, 0.29), hemi);
    vec3 color = (lo + albedo * env_diff) * groove_ao * bed_ao;

    out_color = vec4(aces_tonemap(color), 1.0);
}
