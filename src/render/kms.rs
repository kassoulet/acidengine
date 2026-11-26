//! DRM/KMS output without a compositor (console / Raspberry Pi OS Lite).
//!
//! A GBM surface backs an EGL window surface; each presented frame is wrapped
//! in a DRM framebuffer and scanned out with a page flip. The draw path is the
//! shared [`GlCore`], so the image is identical to the windowed backend.
//!
//! Needs read/write access to `/dev/dri/card*` (video group or root) and no
//! other process holding DRM master (stop the desktop / compositor first).

use std::fs::{File, OpenOptions};
use std::num::NonZeroU32;
use std::os::fd::{AsFd, BorrowedFd};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use anyhow::{anyhow, bail, Context, Result};
use drm::control::{
    connector, crtc, framebuffer, Device as ControlDevice, Event, Mode, ModeTypeFlags,
    PageFlipFlags,
};
use drm::Device as DrmDevice;
use gbm::{BufferObject, BufferObjectFlags, Format};
use glow::HasContext;
use glutin::config::{Api, Config, ConfigSurfaceTypes, ConfigTemplateBuilder};
use glutin::context::{ContextApi, ContextAttributesBuilder, PossiblyCurrentContext, Version};
use glutin::display::{Display, DisplayApiPreference, GlDisplay};
use glutin::prelude::*;
use glutin::surface::{Surface, SurfaceAttributesBuilder, SwapInterval, WindowSurface};
use raw_window_handle::{GbmDisplayHandle, GbmWindowHandle, RawDisplayHandle, RawWindowHandle};

use crate::engine::FrameState;
use crate::lut::LutSize;
use crate::render::gl_core::GlCore;
use crate::render::image::save_ppm_rgba;

/// Thin wrapper so a plain file can act as a DRM device.
struct Card(File);

impl AsFd for Card {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}
impl DrmDevice for Card {}
impl ControlDevice for Card {}

type GbmDevice = gbm::Device<Card>;

/// A framebuffer currently owned by the display (on screen or queued).
struct Scanout {
    bo: BufferObject<()>,
    fb: framebuffer::Handle,
}

pub struct KmsRenderer {
    // Field order is drop order: GL objects, EGL surface/context, then GBM.
    core: GlCore,
    surface: Surface<WindowSurface>,
    context: PossiblyCurrentContext,
    gbm_surface: gbm::Surface<()>,
    device: GbmDevice,
    crtc: crtc::Handle,
    connector: connector::Handle,
    mode: Mode,
    saved: Option<crtc::Info>,
    on_screen: Option<Scanout>,
    queued: Option<Scanout>,
    pub width: u32,
    pub height: u32,
}

/// Open the requested DRM device, or the first `/dev/dri/card*` with a
/// connected display.
fn open_card(path: Option<&Path>) -> Result<(Card, PathBuf)> {
    let open = |p: &Path| -> Result<Card> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(p)
            .with_context(|| {
                format!("failed to open {} (video group / root needed)", p.display())
            })?;
        Ok(Card(file))
    };
    if let Some(path) = path {
        return Ok((open(path)?, path.to_path_buf()));
    }
    let mut last = anyhow!("no /dev/dri/card* device found");
    for i in 0..8 {
        let path = PathBuf::from(format!("/dev/dri/card{i}"));
        if !path.exists() {
            continue;
        }
        match open(&path) {
            Ok(card) => {
                if connected_connector(&card).is_ok() {
                    return Ok((card, path));
                }
                last = anyhow!("{} has no connected display", path.display());
            }
            Err(err) => last = err,
        }
    }
    Err(last)
}

fn connected_connector(card: &Card) -> Result<connector::Info> {
    let res = card.resource_handles().context("reading DRM resources")?;
    res.connectors()
        .iter()
        .filter_map(|c| card.get_connector(*c, true).ok())
        .find(|c| c.state() == connector::State::Connected && !c.modes().is_empty())
        .ok_or_else(|| anyhow!("no connected display with modes"))
}

fn pick_crtc(card: &Card, conn: &connector::Info) -> Result<crtc::Handle> {
    let res = card.resource_handles()?;
    for enc in conn.encoders() {
        let info = card.get_encoder(*enc)?;
        if let Some(crtc) = info.crtc() {
            return Ok(crtc);
        }
        if let Some(crtc) = res.filter_crtcs(info.possible_crtcs()).first() {
            return Ok(*crtc);
        }
    }
    bail!("no usable CRTC for the connected display")
}

/// EGL config whose native visual is a format GBM can scan out.
fn pick_config(display: &Display) -> Result<(Config, Format)> {
    let template = ConfigTemplateBuilder::new()
        .with_surface_type(ConfigSurfaceTypes::WINDOW)
        .with_api(Api::GLES3)
        .build();
    let configs: Vec<Config> = unsafe { display.find_configs(template) }
        .map_err(|e| anyhow!("EGL config query failed: {e}"))?
        .collect();
    for format in [Format::Xrgb8888, Format::Argb8888] {
        for config in &configs {
            if let Config::Egl(egl) = config {
                if egl.native_visual() == format as u32 {
                    return Ok((config.clone(), format));
                }
            }
        }
    }
    bail!("no EGL config matches XRGB8888/ARGB8888 for GBM scanout")
}

impl KmsRenderer {
    pub fn create(device_path: Option<&Path>, size: LutSize) -> Result<Self> {
        let (card, path) = open_card(device_path)?;
        let conn = connected_connector(&card)?;
        let mode = conn
            .modes()
            .iter()
            .find(|m| m.mode_type().contains(ModeTypeFlags::PREFERRED))
            .or_else(|| conn.modes().first())
            .copied()
            .ok_or_else(|| anyhow!("display has no modes"))?;
        let crtc = pick_crtc(&card, &conn)?;
        let saved = card.get_crtc(crtc).ok();
        let (width, height) = {
            let (w, h) = mode.size();
            (u32::from(w), u32::from(h))
        };
        eprintln!(
            "acidengine KMS: {} | {}x{}@{}Hz",
            path.display(),
            width,
            height,
            mode.vrefresh()
        );

        let device = GbmDevice::new(card).context("failed to create GBM device")?;
        let display_handle = RawDisplayHandle::Gbm(GbmDisplayHandle::new(
            NonNull::new(gbm::AsRaw::as_raw_mut(&device).cast()).context("null GBM device")?,
        ));
        let display = unsafe { Display::new(display_handle, DisplayApiPreference::Egl) }
            .map_err(|e| anyhow!("failed to create EGL display on GBM: {e}"))?;
        let (config, format) = pick_config(&display)?;

        let gbm_surface = device
            .create_surface::<()>(
                width,
                height,
                format,
                BufferObjectFlags::SCANOUT | BufferObjectFlags::RENDERING,
            )
            .context("failed to create GBM surface")?;
        let window_handle = RawWindowHandle::Gbm(GbmWindowHandle::new(
            NonNull::new(gbm::AsRaw::as_raw_mut(&gbm_surface).cast())
                .context("null GBM surface")?,
        ));

        let mut context = None;
        let mut last_error = String::from("no GL context API was available");
        for api in [
            ContextApi::Gles(Some(Version::new(3, 0))),
            ContextApi::Gles(None),
        ] {
            let attributes = ContextAttributesBuilder::new()
                .with_context_api(api)
                .build(Some(window_handle));
            match unsafe { display.create_context(&config, &attributes) } {
                Ok(c) => {
                    context = Some(c);
                    break;
                }
                Err(err) => last_error = err.to_string(),
            }
        }
        let not_current =
            context.ok_or_else(|| anyhow!("failed to create GL context: {last_error}"))?;

        let surface_attributes = SurfaceAttributesBuilder::<WindowSurface>::new().build(
            window_handle,
            NonZeroU32::new(width).context("zero width")?,
            NonZeroU32::new(height).context("zero height")?,
        );
        let surface = unsafe { display.create_window_surface(&config, &surface_attributes) }
            .map_err(|e| anyhow!("failed to create EGL surface: {e}"))?;
        let context = not_current
            .make_current(&surface)
            .map_err(|e| anyhow!("failed to make GL context current: {e}"))?;
        // Pacing comes from the page-flip wait, not from eglSwapBuffers.
        let _ = surface.set_swap_interval(&context, SwapInterval::DontWait);

        let gl = unsafe {
            glow::Context::from_loader_function_cstr(|symbol| display.get_proc_address(symbol))
        };
        let version = gl.version();
        let (embedded, major, minor) = (version.is_embedded, version.major, version.minor);
        if embedded && (major, minor) < (3, 0) {
            bail!("OpenGL ES {major}.{minor} is too old; acidengine needs GLES 3.0");
        }
        let core = unsafe { GlCore::new(gl, embedded, size) }
            .context("failed to initialize GL resources")?;

        Ok(Self {
            core,
            surface,
            context,
            gbm_surface,
            device,
            crtc,
            connector: conn.handle(),
            mode,
            saved,
            on_screen: None,
            queued: None,
            width,
            height,
        })
    }

    pub fn gl_info(&self) -> String {
        self.core.gl_info()
    }

    pub fn draw(&mut self, frame: &FrameState) -> Result<()> {
        self.core.draw(frame, self.width, self.height)
    }

    /// Save the frame just drawn (call before [`present`](Self::present)).
    pub fn screenshot(&self, path: impl AsRef<Path>) -> Result<()> {
        let pixels = self.core.capture_rgba(self.width, self.height)?;
        save_ppm_rgba(path, self.width, self.height, &pixels, true)?;
        Ok(())
    }

    /// Swap, then scan the new buffer out. The first frame sets the mode; later
    /// frames queue a page flip and wait for the previous one to land, which
    /// paces the render loop at the display refresh rate.
    pub fn present(&mut self) -> Result<()> {
        self.surface
            .swap_buffers(&self.context)
            .map_err(|e| anyhow!("failed to swap buffers: {e}"))?;
        // SAFETY: the buffer is kept alive in `Scanout` until it is replaced.
        let bo = unsafe { self.gbm_surface.lock_front_buffer() }
            .map_err(|e| anyhow!("failed to lock GBM front buffer: {e:?}"))?;
        let fb = self
            .device
            .add_framebuffer(&bo, 24, 32)
            .context("failed to create DRM framebuffer")?;
        let next = Scanout { bo, fb };

        if self.on_screen.is_none() {
            self.device
                .set_crtc(
                    self.crtc,
                    Some(next.fb),
                    (0, 0),
                    &[self.connector],
                    Some(self.mode),
                )
                .context("failed to set CRTC (is another process holding DRM master?)")?;
            self.on_screen = Some(next);
            return Ok(());
        }

        if self.queued.is_some() {
            self.wait_flip()?;
            let old = self.on_screen.take();
            self.release(old);
            self.on_screen = self.queued.take();
        }
        self.device
            .page_flip(self.crtc, next.fb, PageFlipFlags::EVENT, None)
            .context("page flip failed")?;
        self.queued = Some(next);
        Ok(())
    }

    fn wait_flip(&self) -> Result<()> {
        loop {
            let events = self.device.receive_events().context("reading DRM events")?;
            for event in events {
                if matches!(event, Event::PageFlip(_)) {
                    return Ok(());
                }
            }
        }
    }

    fn release(&self, scanout: Option<Scanout>) {
        if let Some(s) = scanout {
            let _ = self.device.destroy_framebuffer(s.fb);
            drop(s.bo);
        }
    }
}

impl Drop for KmsRenderer {
    fn drop(&mut self) {
        if self.queued.is_some() {
            let _ = self.wait_flip();
        }
        // Hand the display back to the console's original framebuffer.
        if let Some(saved) = &self.saved {
            let _ = self.device.set_crtc(
                self.crtc,
                saved.framebuffer(),
                saved.position(),
                &[self.connector],
                saved.mode(),
            );
        }
        let queued = self.queued.take();
        let on_screen = self.on_screen.take();
        self.release(queued);
        self.release(on_screen);
    }
}
