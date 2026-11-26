//! Shared animation state: palette cycling, deterministic pattern changes,
//! background LUT prefetch and double-buffered cross-fades.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;

use crate::audio::{AudioClip, AudioModulation, AudioReactor};
use crate::lut::{LutSize, LutSpec, Pattern, PatternOverrides, SpatialLut, Warp};
use crate::palette::{Palette, PaletteKind};
use crate::worker::{GeneratedLut, Worker};

/// Constructor parameters shared by the interactive, headless and benchmark
/// front-ends.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub size: LutSize,
    pub pattern: Pattern,
    pub palette: PaletteKind,
    /// Palette cycles per second (one cycle = `palette_len` entries).
    pub cycle_speed: f64,
    pub crossfade_secs: f64,
    /// Seconds between automatic pattern changes; `0` disables auto cycling.
    pub auto_cycle_secs: f64,
    pub warp: Warp,
    pub seed: u64,
    /// LUT worker threads; `0` uses all available cores.
    pub threads: usize,
    pub audio: Option<AudioClip>,
    pub audio_gain: f32,
    /// Per-pattern parameter overrides from `--param`; applied to every LUT,
    /// including auto-cycled patterns.
    pub overrides: PatternOverrides,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            size: LutSize::S1024,
            pattern: Pattern::Rings,
            palette: PaletteKind::Classic,
            cycle_speed: 0.12,
            crossfade_secs: 1.8,
            auto_cycle_secs: 20.0,
            warp: Warp::default(),
            seed: 1,
            threads: 0,
            audio: None,
            audio_gain: 1.0,
            overrides: PatternOverrides::default(),
        }
    }
}

/// Everything the renderer needs for one frame. LUTs and palette are shared
/// immutably so the GL backend can upload only when their identity changes.
#[derive(Clone, Debug)]
pub struct FrameState {
    pub lut_a: Arc<SpatialLut>,
    pub lut_b: Arc<SpatialLut>,
    /// Cross-fade mix in `0..=1`; `0` means fully `lut_a`.
    pub mix: f32,
    /// Palette cycle offset in palette entries.
    pub cycle: f64,
    pub warp: Warp,
    pub palette: Arc<Palette>,
    pub palette_version: u64,
    pub size: LutSize,
}

struct Fade {
    elapsed: f32,
    duration: f32,
}

/// User actions shared by the keyboard front-end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    NextPattern,
    NextPalette,
    TogglePause,
    Faster,
    Slower,
    ResetWarp,
    ZoomIn,
    ZoomOut,
    RotateLeft,
    RotateRight,
    PanLeft,
    PanRight,
    PanUp,
    PanDown,
    CrossfadeFaster,
    CrossfadeSlower,
    Screenshot,
    Quit,
}

pub struct Engine {
    size: LutSize,
    palette: Arc<Palette>,
    palette_kind: PaletteKind,
    palette_version: u64,

    cycle: f64,
    cycle_speed: f64,
    paused: bool,
    auto_cycle_secs: f64,
    auto_timer: f64,

    warp: Warp,
    home_warp: Warp,

    spec: LutSpec,
    lut_a: Arc<SpatialLut>,
    lut_b: Arc<SpatialLut>,
    fade: Option<Fade>,
    crossfade_secs: f64,

    worker: Worker,
    pending: Option<GeneratedLut>,
    want_switch: bool,
    switch_count: u64,
    seed: u64,
    overrides: PatternOverrides,

    audio: Option<AudioReactor>,
    modulation: AudioModulation,

    last_generation: Option<Duration>,
    frames: u64,
}

impl Engine {
    pub fn new(config: EngineConfig) -> Result<Self> {
        let worker = Worker::new(config.threads)?;
        let spec =
            LutSpec::with_overrides(config.pattern, config.size, config.seed, &config.overrides);
        let initial = worker.generate_blocking(spec);

        let palette = Arc::new(Palette::generate(config.palette, config.size.dimension()));
        let audio = match config.audio {
            Some(clip) => Some(AudioReactor::new(clip, config.audio_gain)?),
            None => None,
        };

        let mut engine = Self {
            size: config.size,
            palette,
            palette_kind: config.palette,
            palette_version: 1,
            cycle: 0.0,
            cycle_speed: config.cycle_speed.max(0.0),
            paused: false,
            auto_cycle_secs: config.auto_cycle_secs.max(0.0),
            auto_timer: 0.0,
            warp: config.warp,
            home_warp: config.warp,
            spec,
            lut_a: Arc::clone(&initial.lut),
            lut_b: Arc::clone(&initial.lut),
            fade: None,
            crossfade_secs: config.crossfade_secs.max(0.0),
            worker,
            pending: None,
            want_switch: false,
            switch_count: 0,
            seed: config.seed,
            overrides: config.overrides,
            audio,
            modulation: AudioModulation::default(),
            last_generation: Some(initial.generation_time),
            frames: 0,
        };
        // Generate the first new pattern while the initial frame is shown.
        engine.ensure_prefetch();
        Ok(engine)
    }

    pub fn tick(&mut self, dt: f64) {
        let dt = dt.clamp(0.0, 0.25);

        if let Some(audio) = &mut self.audio {
            self.modulation = audio.update(dt);
        }

        if !self.paused {
            let speed = self.cycle_speed * (1.0 + 0.8 * self.modulation.level as f64);
            let palette_len = self.palette.len() as f64;
            self.cycle = (self.cycle + speed * palette_len * dt).rem_euclid(palette_len);
        }

        if !self.paused && self.auto_cycle_secs > 0.0 {
            self.auto_timer += dt;
            if self.auto_timer >= self.auto_cycle_secs {
                self.auto_timer = 0.0;
                self.advance_pattern();
            }
        }

        if let Some(generated) = self.worker.poll() {
            self.last_generation = Some(generated.generation_time);
            self.pending = Some(generated);
        }
        self.try_switch();

        if let Some(fade) = &mut self.fade {
            fade.elapsed += dt as f32;
            if fade.elapsed >= fade.duration {
                // Freeze the new LUT in the primary slot.
                self.lut_a = Arc::clone(&self.lut_b);
                self.fade = None;
            }
        }
        self.ensure_prefetch();
        self.frames = self.frames.wrapping_add(1);
    }

    /// Request a pattern change. Uses a prefetched LUT when available.
    pub fn advance_pattern(&mut self) {
        self.want_switch = true;
        self.ensure_prefetch();
        self.try_switch();
    }

    pub fn next_palette(&mut self) {
        self.palette_kind = self.palette_kind.next();
        self.palette = Arc::new(Palette::generate(self.palette_kind, self.size.dimension()));
        self.palette_version = self.palette_version.wrapping_add(1);
    }

    pub fn handle(&mut self, command: Command) {
        match command {
            Command::NextPattern => self.advance_pattern(),
            Command::NextPalette => self.next_palette(),
            Command::TogglePause => self.paused = !self.paused,
            Command::Faster => self.set_cycle_speed(self.cycle_speed.max(0.01) * 1.25),
            Command::Slower => self.set_cycle_speed(self.cycle_speed / 1.25),
            Command::ResetWarp => self.warp = self.home_warp,
            Command::ZoomIn => self.warp.zoom_by(1.12),
            Command::ZoomOut => self.warp.zoom_by(1.0 / 1.12),
            Command::RotateLeft => self.warp.rotate_by(-0.087),
            Command::RotateRight => self.warp.rotate_by(0.087),
            Command::PanLeft => self.pan_warp(-1.0 / 64.0, 0.0),
            Command::PanRight => self.pan_warp(1.0 / 64.0, 0.0),
            Command::PanUp => self.pan_warp(0.0, -1.0 / 64.0),
            Command::PanDown => self.pan_warp(0.0, 1.0 / 64.0),
            Command::CrossfadeFaster => self.adjust_crossfade(1.0 / 1.25),
            Command::CrossfadeSlower => self.adjust_crossfade(1.25),
            // Handled by the window front-end (render/capture/quit).
            Command::Screenshot | Command::Quit => {}
        }
    }

    pub fn set_cycle_speed(&mut self, speed: f64) {
        self.cycle_speed = speed.clamp(0.0, 20.0);
    }

    /// Move the warp origin, wrapping around the texture.
    pub fn pan_warp(&mut self, dx: f32, dy: f32) {
        self.warp.center[0] = (self.warp.center[0] + dx).rem_euclid(1.0);
        self.warp.center[1] = (self.warp.center[1] + dy).rem_euclid(1.0);
    }

    /// Scale the cross-fade duration (used by the live controls).
    pub fn adjust_crossfade(&mut self, factor: f64) {
        // Floor so a 0 start can still be raised (0 * factor stays 0).
        let base = if factor > 1.0 {
            self.crossfade_secs.max(0.05)
        } else {
            self.crossfade_secs
        };
        self.crossfade_secs = (base * factor).clamp(0.0, 30.0);
    }

    /// Produce a self-consistent frame snapshot. The audio zoom pulse is
    /// applied here so the base warp stays user-controlled.
    pub fn frame(&self) -> FrameState {
        let mut warp = self.warp;
        if self.audio.is_some() {
            let pulse = 1.0 + 0.06 * self.modulation.bass + 0.10 * self.modulation.beat;
            warp.zoom = (warp.zoom * pulse).clamp(0.1, 32.0);
        }
        FrameState {
            lut_a: Arc::clone(&self.lut_a),
            lut_b: Arc::clone(&self.lut_b),
            mix: self.fade_mix(),
            cycle: self.cycle,
            warp,
            palette: Arc::clone(&self.palette),
            palette_version: self.palette_version,
            size: self.size,
        }
    }

    fn fade_mix(&self) -> f32 {
        match &self.fade {
            None => 0.0,
            Some(fade) => {
                let t = (fade.elapsed / fade.duration).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            }
        }
    }

    fn try_switch(&mut self) {
        if !self.want_switch || self.fade.is_some() {
            return;
        }
        let Some(generated) = self.pending.take() else {
            return;
        };
        self.begin_fade(generated);
        self.want_switch = false;
        self.auto_timer = 0.0;
        self.ensure_prefetch();
    }

    fn begin_fade(&mut self, generated: GeneratedLut) {
        self.last_generation = Some(generated.generation_time);
        self.spec = generated.lut.spec();
        self.lut_b = generated.lut;
        if self.crossfade_secs <= 0.0 {
            self.lut_a = Arc::clone(&self.lut_b);
            self.fade = None;
        } else {
            self.fade = Some(Fade {
                elapsed: 0.0,
                duration: self.crossfade_secs as f32,
            });
        }
        self.switch_count = self.switch_count.wrapping_add(1);
    }

    fn ensure_prefetch(&mut self) {
        if self.pending.is_none() && !self.worker.is_busy() {
            let mut pattern = Pattern::random(
                self.seed
                    .wrapping_add(self.switch_count.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            if pattern == self.spec.pattern {
                pattern = pattern.next();
            }
            self.worker.request(LutSpec::with_overrides(
                pattern,
                self.size,
                self.seed.wrapping_add(self.switch_count),
                &self.overrides,
            ));
        }
    }

    pub fn size(&self) -> LutSize {
        self.size
    }

    pub fn pattern(&self) -> Pattern {
        self.spec.pattern
    }

    pub fn palette(&self) -> &Palette {
        &self.palette
    }

    pub fn palette_kind(&self) -> PaletteKind {
        self.palette_kind
    }

    pub fn cycle(&self) -> f64 {
        self.cycle
    }

    pub fn cycle_speed(&self) -> f64 {
        self.cycle_speed
    }

    pub fn crossfade_secs(&self) -> f64 {
        self.crossfade_secs
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    pub fn warp(&self) -> Warp {
        self.warp
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    pub fn worker_threads(&self) -> usize {
        self.worker.threads()
    }

    pub fn is_fading(&self) -> bool {
        self.fade.is_some()
    }

    pub fn last_generation_time(&self) -> Option<Duration> {
        self.last_generation
    }

    pub fn audio(&self) -> Option<&AudioReactor> {
        self.audio.as_ref()
    }

    pub fn modulation(&self) -> AudioModulation {
        self.modulation
    }
}
