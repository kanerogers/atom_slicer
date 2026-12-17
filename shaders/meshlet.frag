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

layout(push_constant, scalar) uniform Push {
    uint64_t scene_bda;
    uint64_t meshlets_bda;
    uint64_t vertices_bda;
    uint64_t meshlet_verts_bda;
    uint64_t meshlet_tris_bda;
    uint meshlet_count;
    uint _pad;
} pc;

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) perprimitiveEXT flat in uint p_meshlet_id;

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

    vec3 f0 = vec3(0.045); // satin PLA/PETG dielectric
    float d = d_ggx(ndoth, rough);
    float g = g_schlick_ggx(ndotv, rough) * g_schlick_ggx(ndotl, rough);
    vec3 f = fresnel_schlick(hdotv, f0);

    vec3 spec = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    vec3 kd = (vec3(1.0) - f);
    return (kd * albedo / PI + spec) * radiance * ndotl;
}

vec3 studio_env_spec(vec3 r, float rough) {
    // Procedural studio softbox IBL (overhead warm key strip + cool cyan rim strip + dark floor).
    float top_softbox = smoothstep(0.45, 0.92, r.z);
    float side_strip = smoothstep(0.60, 0.95, dot(r, normalize(vec3(0.75, -0.55, 0.35))));
    float rim_strip = smoothstep(0.55, 0.94, dot(r, normalize(vec3(-0.78, 0.45, 0.42))));
    vec3 env = mix(vec3(0.025, 0.036, 0.052), vec3(0.11, 0.16, 0.22), clamp(r.z * 0.5 + 0.5, 0.0, 1.0));
    env += vec3(0.72, 0.78, 0.85) * top_softbox * (1.15 - rough * 0.65);
    env += vec3(0.55, 0.74, 0.90) * side_strip * (0.85 - rough * 0.45);
    env += vec3(0.18, 0.62, 0.78) * rim_strip * (0.75 - rough * 0.40);
    return env;
}

vec3 elevation_ramp(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.05, 0.20, 0.46);
    vec3 c1 = vec3(0.10, 0.64, 0.82);
    vec3 c2 = vec3(0.14, 0.74, 0.44);
    vec3 c3 = vec3(0.92, 0.56, 0.14);
    if (t < 0.35) return mix(c0, c1, t / 0.35);
    if (t < 0.72) return mix(c1, c2, (t - 0.35) / 0.37);
    return mix(c2, c3, (t - 0.72) / 0.28);
}

vec3 meshlet_color(uint id) {
    // Vivid golden-ratio hue wheel so adjacent meshlets pop crisply.
    float h = fract(float(id) * 0.61803398875 + 0.12);
    vec3 rgb = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
    rgb = rgb * rgb * (3.0 - 2.0 * rgb);
    return mix(vec3(0.10, 0.14, 0.20), rgb * 0.72, 0.78);
}

void main() {
    SceneUniform scene = SceneUniform(pc.scene_bda);
    float cut_z = scene.offset_cut.w;
    if (v_world.z > cut_z) {
        discard;
    }

    vec3 geom_n = normalize(v_normal);
    bool front = (scene.bounds_z.w > 0.0) ? gl_FrontFacing : !gl_FrontFacing;
    bool interior = !front && (cut_z < 1e5);
    vec3 n = front ? geom_n : -geom_n;
    vec3 v = normalize(scene.eye.xyz - v_world);

    uint mode = scene.mode_flags.x;
    vec3 albedo;
    float roughness = 0.34;

    if (interior) {
        // Warm satin copper interior when cutaway reveals the inside of a shell.
        albedo = vec3(0.62, 0.24, 0.10);
        roughness = 0.46;
    } else if (mode == 1u) {
        // Overhang diagnostic (>45 deg amber, >60 deg coral-red above bed).
        bool above_bed = v_world.z > scene.bounds_z.z;
        if (above_bed && geom_n.z < -0.8660254) {
            albedo = vec3(0.86, 0.11, 0.15);
            roughness = 0.32;
        } else if (above_bed && geom_n.z < -0.7071068) {
            albedo = vec3(0.92, 0.48, 0.08);
            roughness = 0.34;
        } else {
            albedo = vec3(0.14, 0.23, 0.32);
            roughness = 0.42;
        }
    } else if (mode == 2u) {
        float span = max(scene.bounds_z.y - scene.bounds_z.x, 1e-3);
        albedo = elevation_ramp((v_world.z - scene.bounds_z.x) / span);
        float band_p = v_world.z / 5.0;
        float band = 1.0 - smoothstep(0.6, 1.5, abs(fract(band_p - 0.5) - 0.5) / max(fwidth(band_p), 1e-4));
        albedo = mix(albedo, vec3(0.92, 0.97, 1.0), band * 0.20);
        roughness = 0.36;
    } else if (mode == 3u) {
        // GPU Meshlets cluster view!
        albedo = meshlet_color(p_meshlet_id);
        roughness = 0.36;
    } else if (mode == 4u) {
        // Occluded blueprint shell under crisp wireframe edges.
        albedo = vec3(0.032, 0.056, 0.082);
        roughness = 0.55;
    } else {
        // Studio PBR satin aerospace cyan-slate PLA filament.
        albedo = vec3(0.12, 0.46, 0.62);
        roughness = 0.30;
    }

    // Camera-anchored 3-point studio lighting + upward hemisphere bounce.
    vec3 world_up = vec3(0.0, 0.0, 1.0);
    vec3 cam_right = normalize(cross(v, world_up) + vec3(1e-5, 0.0, 0.0));
    vec3 cam_up = normalize(cross(cam_right, v));
    vec3 key_l = normalize(v * 0.62 + cam_right * 0.48 + cam_up * 0.62);
    vec3 fill_l = normalize(v * 0.28 - cam_right * 0.78 + cam_up * 0.24);
    vec3 rim_l = normalize(-v * 0.40 - cam_right * 0.35 + world_up * 0.85);

    // Analytical build-plate contact AO grounds the base smoothly on the PEI bed.
    float bed_ao = mix(0.58, 1.0, smoothstep(0.0, 7.0, max(v_world.z, 0.0)));
    bed_ao = mix(bed_ao, 1.0, smoothstep(-0.2, 0.5, n.z));

    // Subtle curvature cavity / bevel edge emphasis from screen-space normal derivatives.
    float curv = clamp((length(dFdx(n)) + length(dFdy(n))) * 0.32, 0.0, 0.16);

    vec3 lo = vec3(0.0);
    lo += eval_light(n, v, key_l, albedo, roughness, vec3(2.35, 2.38, 2.42));
    lo += eval_light(n, v, fill_l, albedo, roughness, vec3(0.58, 0.80, 1.05));
    lo += eval_light(n, v, rim_l, albedo, roughness, vec3(0.45, 0.92, 1.10));

    // Diffuse hemisphere IBL + Fresnel softbox reflection.
    float hemi = n.z * 0.5 + 0.5;
    vec3 env_diff = mix(vec3(0.05, 0.07, 0.10), vec3(0.14, 0.21, 0.28), hemi);
    vec3 r = reflect(-v, n);
    vec3 fres = fresnel_schlick(max(dot(n, v), 0.0), vec3(0.045));
    vec3 env_spec = studio_env_spec(r, roughness) * fres * (interior ? 0.35 : 0.95);

    vec3 color = (lo + albedo * env_diff * 1.1 + env_spec) * bed_ao;
    color *= (1.0 + curv * (interior ? -0.35 : 0.55));

    // Crisp glowing mint contour right on the active Z-cutaway edge.
    if (cut_z < 1e5) {
        float dz = abs(cut_z - v_world.z);
        float px = max(fwidth(v_world.z), 0.02);
        float cut_edge = 1.0 - smoothstep(px * 0.6, px * 2.2, dz);
        color = mix(color, vec3(0.42, 1.45, 0.92), cut_edge * 0.95);
    }

    out_color = vec4(aces_tonemap(color), 1.0);
}
