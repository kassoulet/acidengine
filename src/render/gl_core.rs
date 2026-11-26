//! Windowing-independent OpenGL ES 3.0 / GL 3.3 draw path, shared by the
//! winit window backend (`gl`) and the DRM/KMS backend (`kms`).
//!
//! Two `R16UI` spatial textures hold the current and incoming LUTs; a
//! `N x 1` RGBA palette texture is read with REPEAT wrapping. The fragment
//! shader performs the warp, colour cross-fade and palette lookup on the GPU.

use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use glow::HasContext;

use crate::engine::FrameState;
use crate::lut::{LutSize, SpatialLut};

const VERTEX_BODY: &str = include_str!("shaders/acid.vert");
const FRAGMENT_BODY: &str = include_str!("shaders/acid.frag");

pub struct GlCore {
    gl: glow::Context,
    program: glow::Program,
    vao: glow::VertexArray,
    _vbo: glow::Buffer,
    lut_a_tex: glow::Texture,
    lut_b_tex: glow::Texture,
    palette_tex: glow::Texture,
    // Held (not just addressed) so a freed Arc's address can't be reused and mistaken for the same LUT.
    lut_a_cur: Option<Arc<SpatialLut>>,
    lut_b_cur: Option<Arc<SpatialLut>>,
    palette_version: u64,
    lut_size: LutSize,
    embedded: bool,
    uniforms: Uniforms,
}

struct Uniforms {
    lut_a: Option<glow::UniformLocation>,
    lut_b: Option<glow::UniformLocation>,
    palette: Option<glow::UniformLocation>,
    mix: Option<glow::UniformLocation>,
    cycle: Option<glow::UniformLocation>,
    palette_len: Option<glow::UniformLocation>,
    lut_dim: Option<glow::UniformLocation>,
    center: Option<glow::UniformLocation>,
    zoom: Option<glow::UniformLocation>,
    rot_cos: Option<glow::UniformLocation>,
    rot_sin: Option<glow::UniformLocation>,
}

impl GlCore {
    /// # Safety
    /// `gl` must belong to a context that is current on this thread.
    pub unsafe fn new(gl: glow::Context, embedded: bool, size: LutSize) -> Result<Self> {
        let program = create_program(&gl, embedded)?;
        let vao = gl.create_vertex_array().map_err(gl_error)?;
        let vbo = gl.create_buffer().map_err(gl_error)?;
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        let vertices: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, as_bytes(&vertices), glow::STATIC_DRAW);
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 8, 0);

        let lut_a_tex = create_lut_texture(&gl, size)?;
        let lut_b_tex = create_lut_texture(&gl, size)?;
        let palette_tex = create_palette_texture(&gl, size.dimension())?;

        let uniforms = Uniforms {
            lut_a: gl.get_uniform_location(program, "u_lut_a"),
            lut_b: gl.get_uniform_location(program, "u_lut_b"),
            palette: gl.get_uniform_location(program, "u_palette"),
            mix: gl.get_uniform_location(program, "u_mix"),
            cycle: gl.get_uniform_location(program, "u_cycle"),
            palette_len: gl.get_uniform_location(program, "u_palette_len"),
            lut_dim: gl.get_uniform_location(program, "u_lut_dim"),
            center: gl.get_uniform_location(program, "u_center"),
            zoom: gl.get_uniform_location(program, "u_zoom"),
            rot_cos: gl.get_uniform_location(program, "u_rot_cos"),
            rot_sin: gl.get_uniform_location(program, "u_rot_sin"),
        };

        Ok(Self {
            gl,
            program,
            vao,
            _vbo: vbo,
            lut_a_tex,
            lut_b_tex,
            palette_tex,
            lut_a_cur: None,
            lut_b_cur: None,
            palette_version: 0,
            lut_size: size,
            embedded,
            uniforms,
        })
    }

    /// Draw one frame and leave it in the back buffer.
    pub fn draw(&mut self, frame: &FrameState, width: u32, height: u32) -> Result<()> {
        if frame.size != self.lut_size {
            bail!(
                "LUT size changed at runtime ({} -> {}), which is not supported",
                self.lut_size,
                frame.size
            );
        }
        if width == 0 || height == 0 {
            return Ok(());
        }
        // Fade end: engine moves lut_b into slot a; swap textures instead of re-uploading.
        if !same(&self.lut_a_cur, &frame.lut_a) && same(&self.lut_b_cur, &frame.lut_a) {
            std::mem::swap(&mut self.lut_a_tex, &mut self.lut_b_tex);
            std::mem::swap(&mut self.lut_a_cur, &mut self.lut_b_cur);
        }
        if !same(&self.lut_a_cur, &frame.lut_a) {
            self.upload_lut(self.lut_a_tex, &frame.lut_a)?;
            self.lut_a_cur = Some(Arc::clone(&frame.lut_a));
        }
        // Slot b is unused while a == b (mix is 0): skip the upload until a new LUT arrives.
        if !Arc::ptr_eq(&frame.lut_a, &frame.lut_b) && !same(&self.lut_b_cur, &frame.lut_b) {
            self.upload_lut(self.lut_b_tex, &frame.lut_b)?;
            self.lut_b_cur = Some(Arc::clone(&frame.lut_b));
        }
        if frame.palette_version != self.palette_version {
            self.upload_palette(frame)?;
            self.palette_version = frame.palette_version;
        }

        let n = frame.size.dimension() as f32;
        let u = &self.uniforms;
        unsafe {
            self.gl.viewport(0, 0, width as i32, height as i32);
            self.gl.clear_color(0.0, 0.0, 0.0, 1.0);
            self.gl.clear(glow::COLOR_BUFFER_BIT);
            self.gl.use_program(Some(self.program));
            self.gl.bind_vertex_array(Some(self.vao));

            self.gl.active_texture(glow::TEXTURE0);
            self.gl.bind_texture(glow::TEXTURE_2D, Some(self.lut_a_tex));
            self.gl.uniform_1_i32(u.lut_a.as_ref(), 0);
            self.gl.active_texture(glow::TEXTURE1);
            self.gl.bind_texture(glow::TEXTURE_2D, Some(self.lut_b_tex));
            self.gl.uniform_1_i32(u.lut_b.as_ref(), 1);
            self.gl.active_texture(glow::TEXTURE2);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.palette_tex));
            self.gl.uniform_1_i32(u.palette.as_ref(), 2);

            self.gl.uniform_1_f32(u.mix.as_ref(), frame.mix);
            self.gl.uniform_1_f32(u.cycle.as_ref(), frame.cycle as f32);
            self.gl
                .uniform_1_f32(u.palette_len.as_ref(), frame.palette.len() as f32);
            self.gl.uniform_1_f32(u.lut_dim.as_ref(), n);
            self.gl.uniform_2_f32(
                u.center.as_ref(),
                frame.warp.center[0],
                frame.warp.center[1],
            );
            self.gl
                .uniform_1_f32(u.zoom.as_ref(), frame.warp.zoom.clamp(0.02, 64.0));
            let (rot_sin, rot_cos) = frame.warp.rotation.sin_cos();
            self.gl.uniform_1_f32(u.rot_cos.as_ref(), rot_cos);
            self.gl.uniform_1_f32(u.rot_sin.as_ref(), rot_sin);

            self.gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
        }
        Ok(())
    }

    /// Read the back buffer (RGBA, bottom-up, as OpenGL returns it).
    pub fn capture_rgba(&self, width: u32, height: u32) -> Result<Vec<u8>> {
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        unsafe {
            self.gl.read_pixels(
                0,
                0,
                width as i32,
                height as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(&mut pixels)),
            );
            check_gl(&self.gl, "reading the frame buffer")?;
        }
        Ok(pixels)
    }

    pub fn gl_info(&self) -> String {
        format!(
            "{} | {} | {}",
            if self.embedded { "OpenGL ES" } else { "OpenGL" },
            unsafe { self.gl.get_parameter_string(glow::RENDERER) },
            unsafe { self.gl.get_parameter_string(glow::VERSION) }
        )
    }

    fn upload_lut(&self, texture: glow::Texture, lut: &SpatialLut) -> Result<()> {
        let n = lut.size().dimension() as i32;
        unsafe {
            self.gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            self.gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                n,
                n,
                glow::RED_INTEGER,
                glow::UNSIGNED_SHORT,
                glow::PixelUnpackData::Slice(Some(lut.as_bytes())),
            );
            check_gl(&self.gl, "uploading LUT texture")?;
        }
        Ok(())
    }

    fn upload_palette(&self, frame: &FrameState) -> Result<()> {
        let bytes = frame.palette.rgba_bytes();
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.palette_tex));
            self.gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                frame.palette.len() as i32,
                1,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(&bytes)),
            );
            check_gl(&self.gl, "uploading palette texture")?;
        }
        Ok(())
    }
}

fn same(cur: &Option<Arc<SpatialLut>>, new: &Arc<SpatialLut>) -> bool {
    cur.as_ref().is_some_and(|c| Arc::ptr_eq(c, new))
}

unsafe fn create_program(gl: &glow::Context, embedded: bool) -> Result<glow::Program> {
    let header = if embedded {
        "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp usampler2D;\n"
    } else {
        "#version 330 core\n"
    };
    let vertex = compile_shader(gl, glow::VERTEX_SHADER, &format!("{header}{VERTEX_BODY}"))?;
    let fragment = compile_shader(
        gl,
        glow::FRAGMENT_SHADER,
        &format!("{header}{FRAGMENT_BODY}"),
    )?;
    let program = gl.create_program().map_err(gl_error)?;
    gl.attach_shader(program, vertex);
    gl.attach_shader(program, fragment);
    gl.link_program(program);
    if !gl.get_program_link_status(program) {
        let log = gl.get_program_info_log(program);
        gl.delete_program(program);
        bail!("failed to link GL program: {log}");
    }
    gl.detach_shader(program, vertex);
    gl.detach_shader(program, fragment);
    gl.delete_shader(vertex);
    gl.delete_shader(fragment);
    Ok(program)
}

unsafe fn compile_shader(gl: &glow::Context, kind: u32, source: &str) -> Result<glow::Shader> {
    let shader = gl.create_shader(kind).map_err(gl_error)?;
    gl.shader_source(shader, source);
    gl.compile_shader(shader);
    if !gl.get_shader_compile_status(shader) {
        let log = gl.get_shader_info_log(shader);
        gl.delete_shader(shader);
        let stage = if kind == glow::VERTEX_SHADER {
            "vertex"
        } else {
            "fragment"
        };
        bail!("failed to compile {stage} shader: {log}");
    }
    Ok(shader)
}

unsafe fn create_lut_texture(gl: &glow::Context, size: LutSize) -> Result<glow::Texture> {
    let n = size.dimension() as i32;
    let texture = gl.create_texture().map_err(gl_error)?;
    gl.bind_texture(glow::TEXTURE_2D, Some(texture));
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_MIN_FILTER,
        glow::NEAREST as i32,
    );
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_MAG_FILTER,
        glow::NEAREST as i32,
    );
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_WRAP_S,
        glow::CLAMP_TO_EDGE as i32,
    );
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_WRAP_T,
        glow::CLAMP_TO_EDGE as i32,
    );
    gl.tex_image_2d(
        glow::TEXTURE_2D,
        0,
        glow::R16UI as i32,
        n,
        n,
        0,
        glow::RED_INTEGER,
        glow::UNSIGNED_SHORT,
        glow::PixelUnpackData::Slice(None),
    );
    check_gl(gl, "allocating R16UI LUT texture")?;
    gl.bind_texture(glow::TEXTURE_2D, None);
    Ok(texture)
}

unsafe fn create_palette_texture(gl: &glow::Context, len: usize) -> Result<glow::Texture> {
    let texture = gl.create_texture().map_err(gl_error)?;
    gl.bind_texture(glow::TEXTURE_2D, Some(texture));
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_MIN_FILTER,
        glow::LINEAR as i32,
    );
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_MAG_FILTER,
        glow::LINEAR as i32,
    );
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::REPEAT as i32);
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_WRAP_T,
        glow::CLAMP_TO_EDGE as i32,
    );
    gl.tex_image_2d(
        glow::TEXTURE_2D,
        0,
        glow::RGBA8 as i32,
        len as i32,
        1,
        0,
        glow::RGBA,
        glow::UNSIGNED_BYTE,
        glow::PixelUnpackData::Slice(None),
    );
    check_gl(gl, "allocating palette texture")?;
    gl.bind_texture(glow::TEXTURE_2D, None);
    Ok(texture)
}

unsafe fn check_gl(gl: &glow::Context, context: &str) -> Result<()> {
    let error = gl.get_error();
    if error != glow::NO_ERROR {
        bail!("GL error 0x{error:04x} while {context}");
    }
    Ok(())
}

fn gl_error(err: String) -> anyhow::Error {
    anyhow!(err)
}

fn as_bytes<T>(values: &[T]) -> &[u8] {
    // Callers only pass `f32`/`u16` slices, which have no padding.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}
