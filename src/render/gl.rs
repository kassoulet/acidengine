//! Interactive OpenGL ES 3.0 backend (EGL on Raspberry Pi OS / Linux).
//!
//! Two `R16UI` spatial textures hold the current and incoming LUTs; a
//! `N x 1` RGBA palette texture is read with REPEAT wrapping. The fragment
//! shader performs the warp, index cross-fade and palette lookup on the GPU.

use std::num::NonZeroU32;

use anyhow::{anyhow, bail, Context, Result};
use glow::HasContext;
use glutin::config::{Config, ConfigTemplateBuilder};
use glutin::context::{
    ContextApi, ContextAttributesBuilder, GlProfile, NotCurrentContext, PossiblyCurrentContext,
    Version,
};
use glutin::display::GetGlDisplay;
use glutin::prelude::*;
use glutin::surface::{Surface, SwapInterval, WindowSurface};
use glutin_winit::{DisplayBuilder, GlWindow};
use winit::event_loop::ActiveEventLoop;
use winit::raw_window_handle::HasWindowHandle;
use winit::window::{Window, WindowAttributes};

use crate::engine::FrameState;
use crate::lut::LutSize;
use crate::render::gl_core::GlCore;
use crate::render::image::save_ppm_rgba;

pub struct GlWindowState {
    pub window: Window,
    pub renderer: GlRenderer,
}

/// Create the window, EGL display/surface/context and all GL resources.
pub fn create(
    event_loop: &ActiveEventLoop,
    window_attributes: WindowAttributes,
    vsync: bool,
    size: LutSize,
) -> Result<GlWindowState> {
    let template = ConfigTemplateBuilder::new().with_alpha_size(8);
    let display_builder = DisplayBuilder::new().with_window_attributes(Some(window_attributes));
    let (window, config) = display_builder
        .build(event_loop, template, |configs| {
            configs
                .max_by_key(|c| c.num_samples())
                .expect("no compatible GL configuration")
        })
        .map_err(|err| anyhow!("failed to create a GL display/window: {err}"))?;
    let window = window.ok_or_else(|| anyhow!("GL display did not return a window"))?;

    let gl_display = config.display();
    let raw_handle = window
        .window_handle()
        .context("failed to obtain a raw window handle")?
        .as_raw();

    let mut attempts: Vec<(ContextApi, Option<GlProfile>)> = vec![
        (ContextApi::Gles(Some(Version::new(3, 0))), None),
        (ContextApi::Gles(None), None),
        (
            ContextApi::OpenGl(Some(Version::new(3, 3))),
            Some(GlProfile::Core),
        ),
    ];

    let mut not_current: Option<NotCurrentContext> = None;
    let mut last_error = String::from("no GL context API was available");
    for (api, profile) in attempts.drain(..) {
        let mut builder = ContextAttributesBuilder::new().with_context_api(api);
        if let Some(profile) = profile {
            builder = builder.with_profile(profile);
        }
        let attributes = builder.build(Some(raw_handle));
        match unsafe { gl_display.create_context(&config, &attributes) } {
            Ok(context) => {
                not_current = Some(context);
                break;
            }
            Err(err) => last_error = err.to_string(),
        }
    }
    let not_current =
        not_current.ok_or_else(|| anyhow!("failed to create GL context: {last_error}"))?;

    let surface_attributes = window
        .build_surface_attributes(Default::default())
        .context("failed to build GL surface attributes")?;
    let surface = unsafe { gl_display.create_window_surface(&config, &surface_attributes) }
        .map_err(|err| anyhow!("failed to create GL window surface: {err}"))?;
    let context = not_current
        .make_current(&surface)
        .map_err(|err| anyhow!("failed to make GL context current: {err}"))?;

    let interval = if vsync {
        SwapInterval::Wait(NonZeroU32::new(1).expect("1 is non-zero"))
    } else {
        SwapInterval::DontWait
    };
    if let Err(err) = surface.set_swap_interval(&context, interval) {
        eprintln!("acidengine: could not set swap interval ({err}); continuing");
    }

    let gl = unsafe {
        glow::Context::from_loader_function_cstr(|symbol| gl_display.get_proc_address(symbol))
    };
    let version = gl.version();
    let embedded = version.is_embedded;
    let (major, minor) = (version.major, version.minor);
    if embedded && (major, minor) < (3, 0) {
        bail!("OpenGL ES {major}.{minor} is too old; acidengine needs GLES 3.0 for R16UI textures");
    }

    let core =
        unsafe { GlCore::new(gl, embedded, size) }.context("failed to initialize GL resources")?;
    let renderer = GlRenderer {
        core,
        surface,
        context,
        _config: config,
        width: 0,
        height: 0,
    };
    let initial_size = window.inner_size();
    let mut state = GlWindowState { window, renderer };
    state.renderer.width = initial_size.width;
    state.renderer.height = initial_size.height;
    state.window.request_redraw();
    Ok(state)
}

pub struct GlRenderer {
    core: GlCore,
    surface: Surface<WindowSurface>,
    context: PossiblyCurrentContext,
    _config: Config,
    pub width: u32,
    pub height: u32,
}

impl GlRenderer {
    /// Draw one frame and leave it in the back buffer.
    pub fn draw(&mut self, frame: &FrameState, width: u32, height: u32) -> Result<()> {
        self.width = width;
        self.height = height;
        self.core.draw(frame, width, height)
    }

    pub fn present(&self) -> Result<()> {
        self.surface
            .swap_buffers(&self.context)
            .map_err(|err| anyhow!("failed to swap buffers: {err}"))
    }

    pub fn resize(&mut self, window: &Window) {
        window.resize_surface(&self.surface, &self.context);
        let size = window.inner_size();
        self.width = size.width;
        self.height = size.height;
    }

    /// Save the current back buffer as a PPM frame dump.
    pub fn screenshot(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let pixels = self.core.capture_rgba(self.width, self.height)?;
        save_ppm_rgba(path, self.width, self.height, &pixels, true)?;
        Ok(())
    }

    pub fn gl_info(&self) -> String {
        self.core.gl_info()
    }
}
