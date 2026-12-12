#version 450

layout(push_constant) uniform Push {
    mat4 view_proj;
    vec4 params; // x = fits_plate (1.0 or 0.0), y = plate_size (256.0), z = z_offset, w = unused
} pc;

layout(location = 0) out vec2 v_xy;

void main() {
    const vec2 corners[6] = vec2[](
        vec2(0.0, 0.0),
        vec2(1.0, 0.0),
        vec2(1.0, 1.0),
        vec2(0.0, 0.0),
        vec2(1.0, 1.0),
        vec2(0.0, 1.0)
    );
    float s = pc.params.y;
    vec2 xy = corners[gl_VertexIndex] * s;
    v_xy = xy;
    gl_Position = pc.view_proj * vec4(xy, pc.params.z, 1.0);
}
