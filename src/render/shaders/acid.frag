// The version/precision header is prepended at runtime so the same shader
// works on OpenGL ES 3.0 (Raspberry Pi) and desktop OpenGL 3.3.

in vec2 v_uv;
out vec4 frag_color;

uniform usampler2D u_lut_a;
uniform usampler2D u_lut_b;
uniform sampler2D u_palette;

uniform float u_mix;
uniform float u_cycle;
uniform float u_palette_len;
uniform float u_lut_dim;

uniform vec2 u_center;
uniform float u_zoom;
uniform float u_rot_cos;
uniform float u_rot_sin;

uint lut_index(usampler2D lut, vec2 uv) {
    int dim = int(u_lut_dim);
    ivec2 p = ivec2(uv * u_lut_dim);
    // uv is already wrapped with fract(), but guard against round-off at 1.0.
    p = ivec2(p.x % dim, p.y % dim);
    return texelFetch(lut, p, 0).r;
}

// The palette texture is N x 1 with REPEAT wrapping, i.e. a 1D palette
// sampled by the cycled index. GLES has no 1D texture target.
vec4 palette_color(float index) {
    return texture(u_palette, vec2((index + u_cycle + 0.5) / u_palette_len, 0.5));
}

void main() {
    vec2 offset = v_uv - u_center;
    vec2 rotated = vec2(
        offset.x * u_rot_cos - offset.y * u_rot_sin,
        offset.x * u_rot_sin + offset.y * u_rot_cos
    );
    vec2 uv = fract(u_center + rotated / max(u_zoom, 0.02));

    float a = float(lut_index(u_lut_a, uv));
    // Fully on slot a: skip the second lookup (also the steady state).
    vec4 color = palette_color(a);
    if (u_mix > 0.0) {
        // Blend colours, not indices: index blending sweeps through the whole
        // palette wherever the two LUTs wrap differently (rainbow flashes).
        color = mix(color, palette_color(float(lut_index(u_lut_b, uv))), clamp(u_mix, 0.0, 1.0));
    }
    frag_color = color;
}
