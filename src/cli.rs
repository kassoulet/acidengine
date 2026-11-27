//! Command-line interface and runtime loops.

use std::path::PathBuf;
use std::str::FromStr;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};

use crate::audio::AudioClip;
use crate::bench;
use crate::engine::{Engine, EngineConfig};
use crate::lut::{parameter_keys, LutSize, Pattern, PatternOverrides, Warp};
use crate::palette::PaletteKind;
use crate::render::SoftwareRenderer;

pub(crate) const KEYS_HELP: &str = "\
KEYS (window mode):
  N / Right      next pattern        P        next palette
  Space          pause/resume        Up/Down  cycle speed
  I / J / K / L  pan warp origin     R        reset warp
  Z / X          zoom in / out       [ / ]    rotate
  , / .          fade faster/slower  S        screenshot (PPM)
  H              print key help      Q / Esc  quit";

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum VsyncMode {
    On,
    Off,
}

#[derive(Clone, Copy, Debug)]
pub enum PatternChoice {
    Fixed(Pattern),
    Random,
}

impl FromStr for PatternChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.trim().eq_ignore_ascii_case("random") {
            Ok(PatternChoice::Random)
        } else {
            Pattern::from_str(s)
                .map(PatternChoice::Fixed)
                .map_err(|err| err.to_string())
        }
    }
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "acidengine",
    version,
    about = "High-frame-rate procedural AcidWarp-style visuals for Raspberry Pi",
    after_help = KEYS_HELP
)]
pub struct Args {
    /// Spatial LUT resolution: 256 (retro), 1024 (default), 4096 (precision)
    #[arg(long, value_name = "N", default_value = "1024")]
    pub lut: LutSize,

    /// Initial pattern (rings, tunnel, rosette, moire, waves, xorgrid, logspiral,
    /// vortex, kaleidoscope, starburst, domainwarp, plasma, lissajous, diamond,
    /// orbit, mandelbrot, julia, burningship, mandelbox, apollonian, sierpinski, newton, phoenix, fbm, voronoi)
    /// or "random"
    #[arg(long, value_name = "NAME", default_value = "rings")]
    pub pattern: PatternChoice,

    /// Palette (classic, sunset, ice, neon, mono, harmonic)
    #[arg(long, value_name = "NAME", default_value = "classic")]
    pub palette: PaletteKind,

    /// Palette cycles per second; one cycle is a full pass through the palette
    #[arg(long, value_name = "CYCLES", default_value_t = 0.12)]
    pub cycle_speed: f64,

    /// Cross-fade duration between patterns, in seconds
    #[arg(long, value_name = "SECONDS", default_value_t = 1.8)]
    pub crossfade: f64,

    /// Seconds between automatic pattern changes (0 disables)
    #[arg(long, value_name = "SECONDS", default_value_t = 20.0)]
    pub auto_cycle: f64,

    /// Frame-rate cap (0 = uncapped; vsync still applies)
    #[arg(long, value_name = "FPS", default_value_t = 0)]
    pub fps: u32,

    /// Vertical sync
    #[arg(long, value_enum, default_value_t = VsyncMode::On)]
    pub vsync: VsyncMode,

    #[arg(long, default_value_t = 1280)]
    pub width: u32,

    #[arg(long, default_value_t = 720)]
    pub height: u32,

    /// LUT worker threads (0 = all available cores)
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub threads: usize,

    /// Procedural variation seed
    #[arg(long, default_value_t = 1)]
    pub seed: u64,

    /// Override a pattern parameter (repeatable): --param mandelbrot.max_iter=128
    #[arg(long = "param", value_name = "PATTERN.KEY=VALUE")]
    pub param: Vec<String>,

    /// List every pattern's tunable parameter keys and exit
    #[arg(long)]
    pub list_params: bool,

    /// Warp origin X in normalized screen coordinates
    #[arg(long, value_name = "X", default_value_t = 0.5)]
    pub center_x: f32,

    /// Warp origin Y in normalized screen coordinates
    #[arg(long, value_name = "Y", default_value_t = 0.5)]
    pub center_y: f32,

    /// Initial zoom (>1 zooms in)
    #[arg(long, default_value_t = 1.0)]
    pub zoom: f32,

    /// Initial rotation in degrees
    #[arg(long, default_value_t = 0.0)]
    pub rotation: f32,

    /// WAV file driving audio-reactive speed/bass modulation
    #[arg(long, value_name = "PATH")]
    pub audio_file: Option<PathBuf>,

    /// Multiplier applied to audio modulation
    #[arg(long, value_name = "GAIN", default_value_t = 1.0)]
    pub audio_gain: f32,

    /// Open the window fullscreen
    #[arg(long)]
    pub fullscreen: bool,

    /// Render straight to the display via DRM/KMS, without a compositor
    /// (needs the `kms` feature; keys are read from the terminal)
    #[arg(long)]
    pub kms: bool,

    /// DRM device for --kms (default: first /dev/dri/card* with a display)
    #[arg(long, value_name = "PATH")]
    pub drm_device: Option<PathBuf>,

    /// Render without a window using the software renderer
    #[arg(long)]
    pub headless: bool,

    /// Frames to render in headless/benchmark mode
    #[arg(long, value_name = "N", default_value_t = 300)]
    pub frames: u64,

    /// Write one PPM frame to PATH and exit (implies --headless)
    #[arg(long, value_name = "PATH")]
    pub dump_frame: Option<PathBuf>,

    /// Render a deterministic gallery of every effect into DIR and exit.
    /// Without DIR, writes to docs/gallery.
    #[arg(
        long,
        value_name = "DIR",
        num_args = 0..=1,
        default_missing_value = "docs/gallery"
    )]
    pub gallery: Option<PathBuf>,

    /// Measure LUT generation (1 vs N threads), upload staging and frame times
    #[arg(long)]
    pub benchmark: bool,

    /// Print frame statistics once per second (window mode)
    #[arg(long)]
    pub stats: bool,

    /// List available patterns and palettes
    #[arg(long)]
    pub list: bool,
}

impl Args {
    pub fn initial_pattern(&self) -> Pattern {
        match self.pattern {
            PatternChoice::Fixed(pattern) => pattern,
            PatternChoice::Random => Pattern::random(self.seed),
        }
    }

    pub fn pattern_overrides(&self) -> Result<PatternOverrides> {
        let mut overrides = PatternOverrides::default();
        for spec in &self.param {
            overrides.insert(spec)?;
        }
        Ok(overrides)
    }

    pub fn engine_config(&self) -> Result<EngineConfig> {
        let audio = match &self.audio_file {
            Some(path) => Some(
                AudioClip::from_wav_path(path)
                    .with_context(|| format!("loading audio file {}", path.display()))?,
            ),
            None => None,
        };
        Ok(EngineConfig {
            size: self.lut,
            pattern: self.initial_pattern(),
            palette: self.palette,
            cycle_speed: self.cycle_speed,
            crossfade_secs: self.crossfade,
            auto_cycle_secs: self.auto_cycle,
            warp: Warp {
                center: [self.center_x, self.center_y],
                zoom: self.zoom,
                rotation: self.rotation.to_radians(),
            },
            seed: self.seed,
            threads: self.threads,
            audio,
            audio_gain: self.audio_gain,
            overrides: self.pattern_overrides()?,
        })
    }

    fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            bail!("--width and --height must be non-zero");
        }
        if !(0.0..=1.0).contains(&self.center_x) || !(0.0..=1.0).contains(&self.center_y) {
            bail!("--center-x/--center-y must be within 0.0..=1.0");
        }
        if !self.zoom.is_finite() || self.zoom <= 0.0 {
            bail!("--zoom must be a positive finite number");
        }
        if !self.rotation.is_finite() {
            bail!("--rotation must be finite");
        }
        if !self.cycle_speed.is_finite() || self.cycle_speed < 0.0 {
            bail!("--cycle-speed must be finite and non-negative");
        }
        if !self.crossfade.is_finite() || self.crossfade < 0.0 {
            bail!("--crossfade must be finite and non-negative");
        }
        if !self.auto_cycle.is_finite() || self.auto_cycle < 0.0 {
            bail!("--auto-cycle must be finite and non-negative");
        }
        if self.frames == 0 {
            bail!("--frames must be at least 1");
        }
        if !self.audio_gain.is_finite() || self.audio_gain < 0.0 {
            bail!("--audio-gain must be finite and non-negative");
        }
        Ok(())
    }
}

pub fn run() -> Result<()> {
    let args = Args::parse();
    args.validate()?;

    if args.list {
        print_list();
        return Ok(());
    }
    if args.list_params {
        print_params();
        return Ok(());
    }
    if let Some(dir) = &args.gallery {
        let config = crate::gallery::GalleryConfig {
            dir: dir.clone(),
            size: args.lut,
            seed: args.seed,
            overrides: args.pattern_overrides()?,
            ..crate::gallery::GalleryConfig::default()
        };
        let summary = crate::gallery::render(&config)?;
        println!(
            "wrote {} effects and {} palettes to {} (contact sheet {})",
            summary.effects,
            summary.palettes,
            summary.dir.display(),
            summary.contact_sheet.display()
        );
        return Ok(());
    }
    if args.benchmark {
        return bench::run(&args);
    }
    if let Some(path) = &args.dump_frame {
        return dump_frame(&args, path);
    }
    if args.headless {
        return run_headless(&args);
    }

    if args.kms {
        #[cfg(feature = "kms")]
        return crate::kms_app::run(&args);
        #[cfg(not(feature = "kms"))]
        bail!("this build has no KMS backend; rebuild with `--features kms`");
    }

    #[cfg(feature = "gl")]
    {
        gl_app::run(&args)
    }
    #[cfg(not(feature = "gl"))]
    {
        bail!(
            "this build has no GL backend; rebuild with the default `gl` feature, or use --headless / --kms"
        )
    }
}

fn print_list() {
    println!("patterns:");
    for pattern in Pattern::ALL {
        println!("  {}", pattern.as_str());
    }
    println!("palettes:");
    for palette in PaletteKind::ALL {
        println!("  {}", palette.as_str());
    }
}

fn print_params() {
    println!("pattern parameters (use --param pattern.key=value):");
    for pattern in Pattern::ALL {
        println!("  {}:", pattern.as_str());
        for key in parameter_keys(pattern) {
            println!("    {key}");
        }
    }
}

fn describe(engine: &Engine, args: &Args) -> String {
    let audio = match engine.audio() {
        Some(reactor) => format!(", audio {:.1}s loop", reactor.clip_duration_secs()),
        None => String::new(),
    };
    format!(
        "{}x{} | LUT {} | {} threads | pattern {} | palette {}{}",
        args.width,
        args.height,
        engine.size(),
        engine.worker_threads(),
        engine.pattern(),
        engine.palette_kind(),
        audio
    )
}

fn dump_frame(args: &Args, path: &PathBuf) -> Result<()> {
    let mut engine = Engine::new(args.engine_config()?)?;
    let mut renderer = SoftwareRenderer::new(args.width, args.height)?;
    // Advance the palette a little so the dump is not a first-sample frame.
    for _ in 0..60 {
        engine.tick(1.0 / 60.0);
    }
    let frame = engine.frame();
    renderer.render(&frame);
    renderer.save_ppm(path)?;
    println!("wrote {} | {}", path.display(), describe(&engine, args));
    Ok(())
}

fn run_headless(args: &Args) -> Result<()> {
    let frames = args.frames as usize;
    let mut engine = Engine::new(args.engine_config()?)?;
    let mut renderer = SoftwareRenderer::new(args.width, args.height)?;
    println!("acidengine headless: {}", describe(&engine, args));

    let mut times = Vec::with_capacity(frames);
    let wall_start = Instant::now();
    for _ in 0..frames {
        let frame_start = Instant::now();
        engine.tick(1.0 / 60.0);
        let frame = engine.frame();
        renderer.render(&frame);
        times.push(frame_start.elapsed());
    }
    let wall = wall_start.elapsed();
    print_frame_stats("headless", &times, wall);
    Ok(())
}

/// Shared timing summary used by headless mode and the benchmark.
pub fn frame_stats(times: &[Duration]) -> (f64, f64, f64, f64, f64) {
    if times.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut ms: Vec<f64> = times.iter().map(|d| d.as_secs_f64() * 1000.0).collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let avg = ms.iter().sum::<f64>() / ms.len() as f64;
    let percentile = |p: f64| {
        let idx = ((ms.len() - 1) as f64 * p).round() as usize;
        ms[idx]
    };
    (
        avg,
        percentile(0.95),
        percentile(0.99),
        *ms.last().unwrap(),
        ms[0],
    )
}

pub fn print_frame_stats(label: &str, times: &[Duration], wall: Duration) {
    let (avg, p95, p99, max, min) = frame_stats(times);
    let fps = times.len() as f64 / wall.as_secs_f64().max(1e-9);
    println!(
        "{label}: {} frames in {:.3}s -> {:.1} fps | frame ms avg {:.2}, p95 {:.2}, p99 {:.2}, min {:.2}, max {:.2}",
        times.len(),
        wall.as_secs_f64(),
        fps,
        avg,
        p95,
        p99,
        min,
        max
    );
}

#[cfg(feature = "gl")]
mod gl_app {
    use super::*;

    use crate::engine::Command;
    use winit::application::ApplicationHandler;
    use winit::dpi::PhysicalSize;
    use winit::event::{ElementState, KeyEvent, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
    use winit::keyboard::{KeyCode, PhysicalKey};
    use winit::window::{Fullscreen, Window, WindowId};

    use crate::render::{default_screenshot_path, gl};

    pub fn run(args: &Args) -> Result<()> {
        let event_loop = EventLoop::new().context("failed to create the window event loop")?;
        let mut app = App {
            args: args.clone(),
            engine: Engine::new(args.engine_config()?)?,
            state: None,
            last_frame: Instant::now(),
            next_frame: Instant::now(),
            frame_interval: if args.fps > 0 {
                Some(Duration::from_secs_f64(1.0 / args.fps as f64))
            } else {
                None
            },
            stats_at: Instant::now(),
            stats_frames: 0,
            pending_screenshot: None,
            error: None,
        };
        println!("acidengine: {}", describe(&app.engine, args));
        event_loop
            .run_app(&mut app)
            .context("window event loop failed")?;
        match app.error {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    struct App {
        args: Args,
        engine: Engine,
        state: Option<gl::GlWindowState>,
        last_frame: Instant,
        next_frame: Instant,
        frame_interval: Option<Duration>,
        stats_at: Instant,
        stats_frames: u32,
        pending_screenshot: Option<PathBuf>,
        error: Option<anyhow::Error>,
    }

    impl App {
        fn handle_key(&mut self, event_loop: &ActiveEventLoop, key: KeyEvent) {
            if key.state != ElementState::Pressed {
                return;
            }
            let PhysicalKey::Code(code) = key.physical_key else {
                return;
            };
            let command = match code {
                KeyCode::KeyQ | KeyCode::Escape => {
                    event_loop.exit();
                    return;
                }
                KeyCode::KeyS => {
                    self.pending_screenshot = Some(default_screenshot_path());
                    return;
                }
                KeyCode::KeyH => {
                    println!("{KEYS_HELP}");
                    return;
                }
                KeyCode::KeyN | KeyCode::ArrowRight => Command::NextPattern,
                KeyCode::KeyP => Command::NextPalette,
                KeyCode::Space => Command::TogglePause,
                KeyCode::ArrowUp | KeyCode::Equal | KeyCode::NumpadAdd => Command::Faster,
                KeyCode::ArrowDown | KeyCode::Minus | KeyCode::NumpadSubtract => Command::Slower,
                KeyCode::KeyR => Command::ResetWarp,
                KeyCode::KeyZ => Command::ZoomIn,
                KeyCode::KeyX => Command::ZoomOut,
                KeyCode::BracketLeft => Command::RotateLeft,
                KeyCode::BracketRight => Command::RotateRight,
                KeyCode::KeyI => Command::PanUp,
                KeyCode::KeyK => Command::PanDown,
                KeyCode::KeyJ => Command::PanLeft,
                KeyCode::KeyL => Command::PanRight,
                KeyCode::Comma => Command::CrossfadeFaster,
                KeyCode::Period => Command::CrossfadeSlower,
                _ => return,
            };
            self.engine.handle(command);
        }

        fn redraw(&mut self) -> Result<()> {
            let Some(state) = &mut self.state else {
                return Ok(());
            };
            let now = Instant::now();
            let dt = (now - self.last_frame).as_secs_f64().clamp(0.0, 0.25);
            self.last_frame = now;

            self.engine.tick(dt);
            let size = state.window.inner_size();
            let frame = self.engine.frame();
            state.renderer.draw(&frame, size.width, size.height)?;

            if let Some(path) = self.pending_screenshot.take() {
                match state.renderer.screenshot(&path) {
                    Ok(()) => eprintln!("saved screenshot {}", path.display()),
                    Err(err) => eprintln!("screenshot failed: {err:#}"),
                }
            }

            state.renderer.present()?;

            self.stats_frames += 1;
            if self.args.stats {
                let elapsed = self.stats_at.elapsed();
                if elapsed >= Duration::from_secs(1) {
                    eprintln!(
                        "{:.1} fps | pattern {} | palette {} | cycle {:.3} speed {:.3} fade {:.2}s | {}",
                        self.stats_frames as f64 / elapsed.as_secs_f64(),
                        self.engine.pattern(),
                        self.engine.palette_kind(),
                        self.engine.cycle() / self.engine.palette().len() as f64,
                        self.engine.cycle_speed(),
                        self.engine.crossfade_secs(),
                        if self.engine.paused() { "paused" } else { "running" }
                    );
                    self.stats_at = Instant::now();
                    self.stats_frames = 0;
                }
            }
            Ok(())
        }
    }

    impl ApplicationHandler for App {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            if self.state.is_some() {
                if let Some(state) = &self.state {
                    state.window.request_redraw();
                }
                return;
            }
            let attributes = Window::default_attributes()
                .with_title("acidengine")
                .with_inner_size(PhysicalSize::new(self.args.width, self.args.height));
            let attributes = if self.args.fullscreen {
                attributes.with_fullscreen(Some(Fullscreen::Borderless(None)))
            } else {
                attributes
            };
            let vsync = self.args.vsync == VsyncMode::On;
            match gl::create(event_loop, attributes, vsync, self.args.lut) {
                Ok(state) => {
                    eprintln!("acidengine GL: {}", state.renderer.gl_info());
                    self.state = Some(state);
                    self.last_frame = Instant::now();
                    self.next_frame = Instant::now();
                    self.stats_at = Instant::now();
                }
                Err(err) => {
                    self.error = Some(err.context(
                        "failed to open a GL window (use --headless on systems without EGL)",
                    ));
                    event_loop.exit();
                }
            }
        }

        fn window_event(
            &mut self,
            event_loop: &ActiveEventLoop,
            _window_id: WindowId,
            event: WindowEvent,
        ) {
            match event {
                WindowEvent::CloseRequested => event_loop.exit(),
                WindowEvent::KeyboardInput { event, .. } => {
                    // Ignore auto-repeat for toggles, but let speed/zoom repeat
                    // feel natural. To keep the mapping predictable, repeats are
                    // handled only for the adjustable commands.
                    if event.repeat {
                        if let PhysicalKey::Code(code) = event.physical_key {
                            let command = match code {
                                KeyCode::ArrowUp | KeyCode::Equal => Some(Command::Faster),
                                KeyCode::ArrowDown | KeyCode::Minus => Some(Command::Slower),
                                KeyCode::KeyZ => Some(Command::ZoomIn),
                                KeyCode::KeyX => Some(Command::ZoomOut),
                                KeyCode::BracketLeft => Some(Command::RotateLeft),
                                KeyCode::BracketRight => Some(Command::RotateRight),
                                KeyCode::KeyI => Some(Command::PanUp),
                                KeyCode::KeyK => Some(Command::PanDown),
                                KeyCode::KeyJ => Some(Command::PanLeft),
                                KeyCode::KeyL => Some(Command::PanRight),
                                KeyCode::Comma => Some(Command::CrossfadeFaster),
                                KeyCode::Period => Some(Command::CrossfadeSlower),
                                _ => None,
                            };
                            if let Some(command) = command {
                                self.engine.handle(command);
                            }
                        }
                    } else {
                        self.handle_key(event_loop, event);
                    }
                }
                WindowEvent::Resized(_) => {
                    if let Some(state) = &mut self.state {
                        let gl::GlWindowState { window, renderer } = state;
                        renderer.resize(window);
                        window.request_redraw();
                    }
                }
                WindowEvent::RedrawRequested => {
                    if let Err(err) = self.redraw() {
                        self.error = Some(err);
                        event_loop.exit();
                    }
                }
                _ => {}
            }
        }

        fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
            if self.state.is_none() {
                return;
            }
            let now = Instant::now();
            if let Some(interval) = self.frame_interval {
                if now < self.next_frame {
                    event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
                    return;
                }
                self.next_frame = now + interval;
            } else {
                event_loop.set_control_flow(ControlFlow::Poll);
            }
            if let Some(state) = &self.state {
                state.window.request_redraw();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_choice_parses_random_and_named() {
        assert!(matches!(
            "random".parse::<PatternChoice>().unwrap(),
            PatternChoice::Random
        ));
        assert!(matches!(
            "tunnel".parse::<PatternChoice>().unwrap(),
            PatternChoice::Fixed(Pattern::Tunnel)
        ));
        assert!("garbage".parse::<PatternChoice>().is_err());
    }

    #[test]
    fn param_flags_parse_and_validate() {
        let args = Args::try_parse_from([
            "acidengine",
            "--param",
            "mandelbrot.max_iter=96",
            "--param",
            "julia.c_re=-0.8",
        ])
        .unwrap();
        let overrides = args.pattern_overrides().unwrap();
        assert!(!overrides.is_empty());

        let bad = Args::try_parse_from(["acidengine", "--param", "mandelbrot.nope=1"]).unwrap();
        assert!(bad.pattern_overrides().is_err());
    }

    #[test]
    fn gallery_flag_accepts_an_optional_directory() {
        let args = Args::try_parse_from(["acidengine", "--gallery"]).unwrap();
        assert_eq!(args.gallery, Some(PathBuf::from("docs/gallery")));

        let args = Args::try_parse_from(["acidengine", "--gallery", "out/gallery"]).unwrap();
        assert_eq!(args.gallery, Some(PathBuf::from("out/gallery")));
    }

    #[test]
    fn frame_stats_are_sane() {
        let times = [1, 2, 3, 4, 5].map(Duration::from_millis);
        let (avg, p95, _p99, max, min) = frame_stats(&times);
        assert!((avg - 3.0).abs() < 1e-9);
        assert_eq!(min, 1.0);
        assert_eq!(max, 5.0);
        assert!((4.0..=5.0).contains(&p95));
    }
}
