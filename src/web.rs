//! Browser front-end (`web` feature, wasm32): the same LUT generators,
//! palettes and WebGL2/GLES shader as the desktop app, driven from JS.
//!
//! There are no threads on plain wasm, so a requested LUT is generated a few
//! rows per animation frame and cross-faded in once complete.

use std::collections::BTreeMap;
use std::sync::Arc;

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{HtmlCanvasElement, WebGl2RenderingContext};

use crate::engine::FrameState;
use crate::lut::{
    fill_rows, parameter_keys, parameter_range, LutSize, LutSpec, Pattern, PatternOverrides,
    SpatialLut, Warp,
};
use crate::palette::{Palette, PaletteKind};
use crate::render::gl_core::GlCore;

/// Pixels generated per animation frame (a 256 LUT in one frame, 1024 in 16).
const PIXELS_PER_FRAME: usize = 64 * 1024;

struct Generation {
    spec: LutSpec,
    indices: Vec<u16>,
    row: usize,
}

#[wasm_bindgen]
pub struct Player {
    canvas: HtmlCanvasElement,
    gl: GlCore,
    size: LutSize,
    seed: u64,
    switches: u64,
    /// `pattern.key` -> value overrides set from the UI.
    params: BTreeMap<String, f64>,
    spec: LutSpec,
    lut_a: Arc<SpatialLut>,
    lut_b: Arc<SpatialLut>,
    generation: Option<Generation>,
    fade: Option<f32>,
    crossfade_secs: f64,
    palette_kind: PaletteKind,
    palette: Arc<Palette>,
    palette_version: u64,
    cycle: f64,
    cycle_speed: f64,
    paused: bool,
    auto_secs: f64,
    auto_timer: f64,
    warp: Warp,
}

fn js_err(e: impl ToString) -> JsValue {
    JsValue::from_str(&e.to_string())
}

fn parse_size(size: u32) -> Result<LutSize, JsValue> {
    match size {
        256 => Ok(LutSize::S256),
        1024 => Ok(LutSize::S1024),
        _ => Err(js_err("LUT size must be 256 or 1024")),
    }
}

fn make_gl(canvas: &HtmlCanvasElement, size: LutSize) -> Result<GlCore, JsValue> {
    let ctx = canvas
        .get_context("webgl2")?
        .ok_or_else(|| js_err("WebGL2 is not available"))?
        .dyn_into::<WebGl2RenderingContext>()?;
    let gl = glow::Context::from_webgl2_context(ctx);
    // Safety: the context belongs to this canvas and is current on this thread.
    unsafe { GlCore::new(gl, true, size) }.map_err(js_err)
}

#[wasm_bindgen]
impl Player {
    #[wasm_bindgen(constructor)]
    pub fn new(canvas: HtmlCanvasElement, size: u32, seed: u32) -> Result<Player, JsValue> {
        let size = parse_size(size)?;
        let seed = u64::from(seed);
        let spec = LutSpec::new(Pattern::Rings, size, seed);
        let lut = Arc::new(crate::lut::generate_single(&spec));
        let palette_kind = PaletteKind::Classic;
        Ok(Player {
            gl: make_gl(&canvas, size)?,
            canvas,
            size,
            seed,
            switches: 0,
            params: BTreeMap::new(),
            spec,
            lut_a: Arc::clone(&lut),
            lut_b: lut,
            generation: None,
            fade: None,
            crossfade_secs: 1.8,
            palette_kind,
            palette: Arc::new(Palette::generate(palette_kind, size.dimension())),
            palette_version: 1,
            cycle: 0.0,
            cycle_speed: 0.12,
            paused: false,
            auto_secs: 0.0,
            auto_timer: 0.0,
            warp: Warp::default(),
        })
    }

    // ---- lists for building the UI ----

    pub fn patterns() -> Vec<String> {
        Pattern::ALL.iter().map(|p| p.to_string()).collect()
    }

    pub fn palettes() -> Vec<String> {
        PaletteKind::ALL.iter().map(|p| p.to_string()).collect()
    }

    /// Parameters of the current pattern as `key,min,max,value` lines.
    pub fn param_info(&self) -> String {
        let pattern = self.spec.pattern;
        let dump = self.spec.params_debug();
        let mut out = String::new();
        for key in parameter_keys(pattern) {
            let Some((min, max)) = parameter_range(pattern, key) else {
                continue;
            };
            // `key: 1.5` inside the Debug dump; derived-name mismatches
            // (e.g. translate_u) fall back to the range midpoint.
            let value = dump
                .split_once(&format!(" {key}: "))
                .and_then(|(_, rest)| rest.split([',', ' ', ')', '}']).next()?.parse::<f64>().ok())
                .unwrap_or((min + max) / 2.0);
            out.push_str(&format!("{key},{min},{max},{value}\n"));
        }
        out
    }

    pub fn pattern(&self) -> String {
        self.spec.pattern.to_string()
    }

    // ---- settings ----

    pub fn set_pattern(&mut self, name: &str) -> Result<(), JsValue> {
        let pattern: Pattern = name.parse().map_err(js_err)?;
        self.request(pattern);
        Ok(())
    }

    /// Switch to a random other pattern (also used by auto-change).
    pub fn next_pattern(&mut self) {
        self.switches += 1;
        let mut pattern = Pattern::random(
            self.seed
                .wrapping_add(self.switches.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        if pattern == self.spec.pattern {
            pattern = pattern.next();
        }
        self.request(pattern);
    }

    pub fn set_param(&mut self, key: &str, value: f64) -> Result<(), JsValue> {
        let text = format!("{}.{key}={value}", self.spec.pattern);
        // Validate with the same code path as `--param`.
        PatternOverrides::default().insert(&text).map_err(js_err)?;
        self.params
            .insert(format!("{}.{key}", self.spec.pattern), value);
        self.request(self.spec.pattern);
        Ok(())
    }

    pub fn reset_params(&mut self) {
        self.params.clear();
        self.request(self.spec.pattern);
    }

    pub fn set_seed(&mut self, seed: u32) {
        self.seed = u64::from(seed);
        self.request(self.spec.pattern);
    }

    pub fn set_palette(&mut self, name: &str) -> Result<(), JsValue> {
        self.palette_kind = name.parse().map_err(js_err)?;
        self.rebuild_palette();
        Ok(())
    }

    /// Switching size rebuilds the GL textures and generates synchronously.
    pub fn set_lut_size(&mut self, size: u32) -> Result<(), JsValue> {
        let size = parse_size(size)?;
        if size == self.size {
            return Ok(());
        }
        self.gl = make_gl(&self.canvas, size)?;
        self.size = size;
        self.generation = None;
        self.fade = None;
        let lut = Arc::new(crate::lut::generate_single(
            &self.make_spec(self.spec.pattern),
        ));
        self.spec = lut.spec();
        self.lut_a = Arc::clone(&lut);
        self.lut_b = lut;
        self.rebuild_palette();
        Ok(())
    }

    pub fn set_cycle_speed(&mut self, speed: f64) {
        self.cycle_speed = speed.clamp(0.0, 20.0);
    }

    pub fn set_crossfade(&mut self, secs: f64) {
        self.crossfade_secs = secs.clamp(0.0, 30.0);
    }

    /// Seconds between automatic pattern changes; `0` disables.
    pub fn set_auto_change(&mut self, secs: f64) {
        self.auto_secs = secs.max(0.0);
        self.auto_timer = 0.0;
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    // ---- warp ----

    pub fn zoom_by(&mut self, factor: f32) {
        self.warp.zoom_by(factor);
    }

    pub fn rotate_by(&mut self, radians: f32) {
        self.warp.rotate_by(radians);
    }

    pub fn pan_by(&mut self, dx: f32, dy: f32) {
        self.warp.center[0] = (self.warp.center[0] + dx).rem_euclid(1.0);
        self.warp.center[1] = (self.warp.center[1] + dy).rem_euclid(1.0);
    }

    pub fn reset_warp(&mut self) {
        self.warp = Warp::default();
    }

    // ---- frame loop ----

    /// Advance animation state by `dt` seconds and draw one frame.
    pub fn tick(&mut self, dt: f64) -> Result<(), JsValue> {
        let dt = dt.clamp(0.0, 0.25);
        if !self.paused {
            let len = self.palette.len() as f64;
            self.cycle = (self.cycle + self.cycle_speed * len * dt).rem_euclid(len);
            if self.auto_secs > 0.0 {
                self.auto_timer += dt;
                if self.auto_timer >= self.auto_secs {
                    self.auto_timer = 0.0;
                    self.next_pattern();
                }
            }
        }
        self.step_generation();
        if let Some(elapsed) = &mut self.fade {
            *elapsed += dt as f32;
            if f64::from(*elapsed) >= self.crossfade_secs {
                self.lut_a = Arc::clone(&self.lut_b);
                self.fade = None;
            }
        }
        let (w, h) = (self.canvas.width(), self.canvas.height());
        self.gl.draw(&self.frame(), w, h).map_err(js_err)
    }

    /// `true` while a requested LUT is still being generated.
    pub fn busy(&self) -> bool {
        self.generation.is_some()
    }
}

impl Player {
    fn make_spec(&self, pattern: Pattern) -> LutSpec {
        let mut overrides = PatternOverrides::default();
        for (name, value) in &self.params {
            // Entries were validated in `set_param`.
            let _ = overrides.insert(&format!("{name}={value}"));
        }
        LutSpec::with_overrides(pattern, self.size, self.seed, &overrides)
    }

    /// Start (or restart) generating `pattern` with the current settings.
    fn request(&mut self, pattern: Pattern) {
        let spec = self.make_spec(pattern);
        let n = self.size.dimension();
        self.spec = spec;
        self.generation = Some(Generation {
            spec,
            indices: vec![0; n * n],
            row: 0,
        });
    }

    fn step_generation(&mut self) {
        let Some(g) = &mut self.generation else {
            return;
        };
        let n = self.size.dimension();
        let end = (g.row + (PIXELS_PER_FRAME / n).max(1)).min(n);
        fill_rows(&g.spec, &mut g.indices, g.row, end);
        g.row = end;
        if end < n {
            return;
        }
        let g = self.generation.take().expect("generation in progress");
        let lut = Arc::new(SpatialLut::from_parts(g.spec, g.indices));
        // A fade still in progress is cut short so the new one starts from
        // what is currently shown.
        self.lut_a = Arc::clone(&self.lut_b);
        self.lut_b = lut;
        if self.crossfade_secs <= 0.0 {
            self.lut_a = Arc::clone(&self.lut_b);
            self.fade = None;
        } else {
            self.fade = Some(0.0);
        }
    }

    fn rebuild_palette(&mut self) {
        self.palette = Arc::new(Palette::generate(self.palette_kind, self.size.dimension()));
        self.palette_version += 1;
    }

    fn frame(&self) -> FrameState {
        let mix = self.fade.map_or(0.0, |elapsed| {
            let t = (f64::from(elapsed) / self.crossfade_secs.max(1e-6)).clamp(0.0, 1.0) as f32;
            t * t * (3.0 - 2.0 * t)
        });
        FrameState {
            lut_a: Arc::clone(&self.lut_a),
            lut_b: Arc::clone(&self.lut_b),
            mix,
            cycle: self.cycle,
            warp: self.warp,
            palette: Arc::clone(&self.palette),
            palette_version: self.palette_version,
            size: self.size,
        }
    }
}
