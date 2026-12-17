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
    vec2 xy = corners[gl_VertexIndex] * pc.plate_size;
    v_xy = xy;
    SceneUniform scene = SceneUniform(pc.scene_bda);
    gl_Position = scene.view_proj * vec4(xy, pc.z_offset, 1.0);
}
