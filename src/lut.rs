//! Spatial phase LUTs and the procedural pattern library.
//!
//! Every generator is a pure function of `(pattern, x, y, size, seed)`, so a
//! LUT is deterministic and can be generated on any worker thread. The
//! resulting indices always live in `0..palette_len` (with
//! `palette_len == size.dimension()`).

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;
use thiserror::Error;

const TAU: f64 = std::f64::consts::TAU;
const PI: f64 = std::f64::consts::PI;

/// Supported spatial LUT resolutions.
///
/// The palette length always matches the LUT dimension, so an index is a
/// direct palette address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LutSize {
    /// Classic retro mode: 256x256 LUT, 256 palette entries.
    S256,
    /// Default sweet spot: 1024x1024 LUT, 1024 palette entries.
    S1024,
    /// High precision / deep zoom: 4096x4096 LUT, 4096 palette entries.
    S4096,
}

impl LutSize {
    pub const ALL: [LutSize; 3] = [LutSize::S256, LutSize::S1024, LutSize::S4096];

    pub const fn dimension(self) -> usize {
        match self {
            LutSize::S256 => 256,
            LutSize::S1024 => 1024,
            LutSize::S4096 => 4096,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            LutSize::S256 => "256",
            LutSize::S1024 => "1024",
            LutSize::S4096 => "4096",
        }
    }

    /// Bytes of one `u16` LUT at this size.
    pub const fn byte_len(self) -> usize {
        let n = self.dimension();
        n * n * std::mem::size_of::<u16>()
    }
}

impl fmt::Display for LutSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LutSize {
    type Err = LutSizeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "256" => Ok(LutSize::S256),
            "1024" => Ok(LutSize::S1024),
            "4096" => Ok(LutSize::S4096),
            other => Err(LutSizeError(other.to_owned())),
        }
    }
}

#[derive(Debug, Error)]
#[error("unsupported LUT size {0:?}; expected one of 256, 1024, 4096")]
pub struct LutSizeError(pub String);

/// Built-in procedural pattern families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pattern {
    Rings,
    Tunnel,
    Rosette,
    Moire,
    Waves,
    XorGrid,
    LogSpiral,
    VortexTwist,
    Kaleidoscope,
    Starburst,
    DomainWarp,
    Plasma,
    Lissajous,
    DiamondRings,
    OrbitTrap,
    SmoothMandelbrot,
    JuliaSet,
    BurningShip,
    MandelboxFold,
    ApollonianInversion,
    SierpinskiFold,
    Newton,
    Phoenix,
    ValueFbm,
    Voronoi,
}

impl Pattern {
    pub const ALL: [Pattern; 25] = [
        Pattern::Rings,
        Pattern::Tunnel,
        Pattern::Rosette,
        Pattern::Moire,
        Pattern::Waves,
        Pattern::XorGrid,
        Pattern::LogSpiral,
        Pattern::VortexTwist,
        Pattern::Kaleidoscope,
        Pattern::Starburst,
        Pattern::DomainWarp,
        Pattern::Plasma,
        Pattern::Lissajous,
        Pattern::DiamondRings,
        Pattern::OrbitTrap,
        Pattern::SmoothMandelbrot,
        Pattern::JuliaSet,
        Pattern::BurningShip,
        Pattern::MandelboxFold,
        Pattern::ApollonianInversion,
        Pattern::SierpinskiFold,
        Pattern::Newton,
        Pattern::Phoenix,
        Pattern::ValueFbm,
        Pattern::Voronoi,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Pattern::Rings => "rings",
            Pattern::Tunnel => "tunnel",
            Pattern::Rosette => "rosette",
            Pattern::Moire => "moire",
            Pattern::Waves => "waves",
            Pattern::XorGrid => "xorgrid",
            Pattern::LogSpiral => "logspiral",
            Pattern::VortexTwist => "vortex",
            Pattern::Kaleidoscope => "kaleidoscope",
            Pattern::Starburst => "starburst",
            Pattern::DomainWarp => "domainwarp",
            Pattern::Plasma => "plasma",
            Pattern::Lissajous => "lissajous",
            Pattern::DiamondRings => "diamond",
            Pattern::OrbitTrap => "orbit",
            Pattern::SmoothMandelbrot => "mandelbrot",
            Pattern::JuliaSet => "julia",
            Pattern::BurningShip => "burningship",
            Pattern::MandelboxFold => "mandelbox",
            Pattern::ApollonianInversion => "apollonian",
            Pattern::SierpinskiFold => "sierpinski",
            Pattern::Newton => "newton",
            Pattern::Phoenix => "phoenix",
            Pattern::ValueFbm => "fbm",
            Pattern::Voronoi => "voronoi",
        }
    }

    /// Next pattern in the built-in cycle order.
    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|p| *p == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    /// Deterministic pseudo-random choice (used for auto-cycling/prefetch).
    pub fn random(seed: u64) -> Self {
        let idx = (splitmix64(seed) % Self::ALL.len() as u64) as usize;
        Self::ALL[idx]
    }
}

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Pattern {
    type Err = PatternError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace(['_', '-'], "")
            .as_str()
        {
            "rings" | "rings1" => Ok(Pattern::Rings),
            "tunnel" => Ok(Pattern::Tunnel),
            "rosette" | "rosettes" | "polar" => Ok(Pattern::Rosette),
            "moire" | "interference" | "dualmoire" => Ok(Pattern::Moire),
            "waves" | "wave" => Ok(Pattern::Waves),
            "xorgrid" | "xor" | "grid" => Ok(Pattern::XorGrid),
            "logspiral" | "spiral" | "log" => Ok(Pattern::LogSpiral),
            "vortex" | "vortextwist" | "swirl" => Ok(Pattern::VortexTwist),
            "kaleidoscope" | "hyperbolickaleidoscope" | "mandala" => Ok(Pattern::Kaleidoscope),
            "starburst" | "pinwheel" | "rays" => Ok(Pattern::Starburst),
            "domainwarp" | "domainwarpgrid" | "liquid" => Ok(Pattern::DomainWarp),
            "plasma" | "plasmasum" => Ok(Pattern::Plasma),
            "lissajous" | "lissajousweb" | "web" => Ok(Pattern::Lissajous),
            "diamond" | "diamondrings" | "minkowski" => Ok(Pattern::DiamondRings),
            "orbit" | "orbittrap" | "orbittrapfold" | "fold" => Ok(Pattern::OrbitTrap),
            "mandelbrot" | "smoothmandelbrot" => Ok(Pattern::SmoothMandelbrot),
            "julia" | "juliaset" | "juliafield" => Ok(Pattern::JuliaSet),
            "burningship" | "ship" => Ok(Pattern::BurningShip),
            "mandelbox" | "mandelboxfold" | "boxfold" => Ok(Pattern::MandelboxFold),
            "apollonian" | "apollonianinversion" | "apolloniangasket" | "gasket" => {
                Ok(Pattern::ApollonianInversion)
            }
            "sierpinski" | "sierpinskifold" | "trianglefold" | "sierpinskigasket" => {
                Ok(Pattern::SierpinskiFold)
            }
            "newton" | "newtonbasins" | "basins" => Ok(Pattern::Newton),
            "phoenix" | "phoenixfractal" => Ok(Pattern::Phoenix),
            "fbm" | "valuefbm" | "noise" | "clouds" => Ok(Pattern::ValueFbm),
            "voronoi" | "cells" | "cellular" => Ok(Pattern::Voronoi),
            other => Err(PatternError(other.to_owned())),
        }
    }
}

#[derive(Debug, Error)]
#[error(
    "unknown pattern {0:?}; expected one of rings, tunnel, rosette, moire, waves, xorgrid, logspiral, vortex, kaleidoscope, starburst, domainwarp, plasma, lissajous, diamond, orbit, mandelbrot, julia, burningship, mandelbox, apollonian, sierpinski, newton, phoenix, fbm, voronoi"
)]
pub struct PatternError(pub String);

/// Description of one LUT generation request. Cheap to clone and send to
/// worker threads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LutSpec {
    pub pattern: Pattern,
    pub size: LutSize,
    pub seed: u64,
    params: PatternParams,
}

impl LutSpec {
    pub fn new(pattern: Pattern, size: LutSize, seed: u64) -> Self {
        Self {
            pattern,
            size,
            seed,
            params: PatternParams::from_seed(pattern, seed),
        }
    }

    /// `Debug` dump of the resolved parameters (the web UI reads current
    /// slider values from it, so the pattern structs need no getters).
    pub fn params_debug(&self) -> String {
        format!("{:?}", self.params)
    }

    /// Build a spec with per-pattern parameter overrides applied. Defaults not
    /// mentioned by the overrides still come from `seed`.
    pub fn with_overrides(
        pattern: Pattern,
        size: LutSize,
        seed: u64,
        overrides: &PatternOverrides,
    ) -> Self {
        Self {
            pattern,
            size,
            seed,
            params: overrides.resolve(pattern, seed),
        }
    }
}

/// `--param` overrides, keyed by pattern. Validated once on the CLI so LUT
/// generation only ever sees finite, in-range values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PatternOverrides {
    entries: Vec<ParamOverride>,
}

#[derive(Clone, Debug, PartialEq)]
struct ParamOverride {
    pattern: Pattern,
    key: String,
    value: f64,
}

impl PatternOverrides {
    /// Parse `pattern.parameter=value`, e.g. `mandelbrot.max_iter=128`.
    pub fn insert(&mut self, text: &str) -> Result<(), ParamError> {
        let (lhs, rhs) = text
            .split_once('=')
            .ok_or_else(|| ParamError::Format(text.to_owned()))?;
        let (pattern_name, key) = lhs
            .split_once('.')
            .ok_or_else(|| ParamError::Format(text.to_owned()))?;
        let pattern: Pattern = pattern_name
            .trim()
            .parse()
            .map_err(|_| ParamError::UnknownPattern(pattern_name.trim().to_owned()))?;
        let value: f64 = rhs
            .trim()
            .parse()
            .map_err(|_| ParamError::Value(rhs.trim().to_owned()))?;
        let key = key.trim().to_ascii_lowercase().replace('-', "_");
        if key.is_empty() {
            return Err(ParamError::Format(text.to_owned()));
        }

        // Validate against the resolved defaults so unknown keys and bad
        // ranges fail before a worker is started.
        let mut probe = PatternParams::from_seed(pattern, 0);
        probe.set(&key, value)?;

        self.entries.push(ParamOverride {
            pattern,
            key,
            value,
        });
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn resolve(&self, pattern: Pattern, seed: u64) -> PatternParams {
        let mut params = PatternParams::from_seed(pattern, seed);
        for entry in self.entries.iter().filter(|e| e.pattern == pattern) {
            // Already validated by `insert`. Later entries intentionally win.
            let _ = params.set(&entry.key, entry.value);
        }
        params
    }
}

/// Error returned by [`PatternOverrides::insert`] and parameter parsing.
#[derive(Debug, Error)]
pub enum ParamError {
    #[error("expected pattern.parameter=value, got {0:?}")]
    Format(String),
    #[error("unknown pattern {0:?} in parameter override")]
    UnknownPattern(String),
    #[error("value {0:?} is not a number")]
    Value(String),
    #[error("{pattern} has no parameter {key:?} (run --list-params)")]
    UnknownKey { pattern: Pattern, key: String },
    #[error("parameter {key:?} must be finite")]
    NotFinite { key: String },
    #[error("parameter {key:?} must be between {min} and {max} (got {value})")]
    OutOfRange {
        key: String,
        value: f64,
        min: f64,
        max: f64,
    },
}

/// The tunable parameters for one pattern, resolved from `seed` and optionally
/// overridden from the CLI. Resolving once per LUT keeps the per-pixel path
/// free of string parsing.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PatternParams {
    Rings(RingsParams),
    Tunnel(TunnelParams),
    Rosette(RosetteParams),
    Moire(DualMoireParams),
    Waves(WavesParams),
    XorGrid(XorGridParams),
    LogSpiral(LogSpiralParams),
    Vortex(VortexParams),
    Kaleidoscope(KaleidoscopeParams),
    Starburst(StarburstParams),
    DomainWarp(DomainWarpParams),
    Plasma(PlasmaParams),
    Lissajous(LissajousParams),
    Diamond(DiamondParams),
    Orbit(OrbitTrapParams),
    Mandelbrot(MandelbrotParams),
    Julia(JuliaParams),
    BurningShip(BurningShipParams),
    Mandelbox(MandelboxParams),
    Apollonian(ApollonianParams),
    Sierpinski(SierpinskiParams),
    Newton(NewtonParams),
    Phoenix(PhoenixParams),
    ValueFbm(FbmParams),
    Voronoi(VoronoiParams),
}

impl PatternParams {
    fn from_seed(pattern: Pattern, seed: u64) -> Self {
        match pattern {
            Pattern::Rings => Self::Rings(RingsParams::from_seed(seed)),
            Pattern::Tunnel => Self::Tunnel(TunnelParams::from_seed(seed)),
            Pattern::Rosette => Self::Rosette(RosetteParams::from_seed(seed)),
            Pattern::Moire => Self::Moire(DualMoireParams::from_seed(seed)),
            Pattern::Waves => Self::Waves(WavesParams::from_seed(seed)),
            Pattern::XorGrid => Self::XorGrid(XorGridParams::from_seed(seed)),
            Pattern::LogSpiral => Self::LogSpiral(LogSpiralParams::from_seed(seed)),
            Pattern::VortexTwist => Self::Vortex(VortexParams::from_seed(seed)),
            Pattern::Kaleidoscope => Self::Kaleidoscope(KaleidoscopeParams::from_seed(seed)),
            Pattern::Starburst => Self::Starburst(StarburstParams::from_seed(seed)),
            Pattern::DomainWarp => Self::DomainWarp(DomainWarpParams::from_seed(seed)),
            Pattern::Plasma => Self::Plasma(PlasmaParams::from_seed(seed)),
            Pattern::Lissajous => Self::Lissajous(LissajousParams::from_seed(seed)),
            Pattern::DiamondRings => Self::Diamond(DiamondParams::from_seed(seed)),
            Pattern::OrbitTrap => Self::Orbit(OrbitTrapParams::from_seed(seed)),
            Pattern::SmoothMandelbrot => Self::Mandelbrot(MandelbrotParams::from_seed(seed)),
            Pattern::JuliaSet => Self::Julia(JuliaParams::from_seed(seed)),
            Pattern::BurningShip => Self::BurningShip(BurningShipParams::from_seed(seed)),
            Pattern::MandelboxFold => Self::Mandelbox(MandelboxParams::from_seed(seed)),
            Pattern::ApollonianInversion => Self::Apollonian(ApollonianParams::from_seed(seed)),
            Pattern::SierpinskiFold => Self::Sierpinski(SierpinskiParams::from_seed(seed)),
            Pattern::Newton => Self::Newton(NewtonParams::from_seed(seed)),
            Pattern::Phoenix => Self::Phoenix(PhoenixParams::from_seed(seed)),
            Pattern::ValueFbm => Self::ValueFbm(FbmParams::from_seed(seed)),
            Pattern::Voronoi => Self::Voronoi(VoronoiParams::from_seed(seed)),
        }
    }

    fn pattern(&self) -> Pattern {
        match self {
            Self::Rings(_) => Pattern::Rings,
            Self::Tunnel(_) => Pattern::Tunnel,
            Self::Rosette(_) => Pattern::Rosette,
            Self::Moire(_) => Pattern::Moire,
            Self::Waves(_) => Pattern::Waves,
            Self::XorGrid(_) => Pattern::XorGrid,
            Self::LogSpiral(_) => Pattern::LogSpiral,
            Self::Vortex(_) => Pattern::VortexTwist,
            Self::Kaleidoscope(_) => Pattern::Kaleidoscope,
            Self::Starburst(_) => Pattern::Starburst,
            Self::DomainWarp(_) => Pattern::DomainWarp,
            Self::Plasma(_) => Pattern::Plasma,
            Self::Lissajous(_) => Pattern::Lissajous,
            Self::Diamond(_) => Pattern::DiamondRings,
            Self::Orbit(_) => Pattern::OrbitTrap,
            Self::Mandelbrot(_) => Pattern::SmoothMandelbrot,
            Self::Julia(_) => Pattern::JuliaSet,
            Self::BurningShip(_) => Pattern::BurningShip,
            Self::Mandelbox(_) => Pattern::MandelboxFold,
            Self::Apollonian(_) => Pattern::ApollonianInversion,
            Self::Sierpinski(_) => Pattern::SierpinskiFold,
            Self::Newton(_) => Pattern::Newton,
            Self::Phoenix(_) => Pattern::Phoenix,
            Self::ValueFbm(_) => Pattern::ValueFbm,
            Self::Voronoi(_) => Pattern::Voronoi,
        }
    }

    fn set(&mut self, key: &str, value: f64) -> Result<(), ParamError> {
        let setter = ParamSetter { key, value };
        let pattern = self.pattern();
        let recognized = match self {
            Self::Rings(p) => p.set(&setter)?,
            Self::Tunnel(p) => p.set(&setter)?,
            Self::Rosette(p) => p.set(&setter)?,
            Self::Moire(p) => p.set(&setter)?,
            Self::Waves(p) => p.set(&setter)?,
            Self::XorGrid(p) => p.set(&setter)?,
            Self::LogSpiral(p) => p.set(&setter)?,
            Self::Vortex(p) => p.set(&setter)?,
            Self::Kaleidoscope(p) => p.set(&setter)?,
            Self::Starburst(p) => p.set(&setter)?,
            Self::DomainWarp(p) => p.set(&setter)?,
            Self::Plasma(p) => p.set(&setter)?,
            Self::Lissajous(p) => p.set(&setter)?,
            Self::Diamond(p) => p.set(&setter)?,
            Self::Orbit(p) => p.set(&setter)?,
            Self::Mandelbrot(p) => p.set(&setter)?,
            Self::Julia(p) => p.set(&setter)?,
            Self::BurningShip(p) => p.set(&setter)?,
            Self::Mandelbox(p) => p.set(&setter)?,
            Self::Apollonian(p) => p.set(&setter)?,
            Self::Sierpinski(p) => p.set(&setter)?,
            Self::Newton(p) => p.set(&setter)?,
            Self::Phoenix(p) => p.set(&setter)?,
            Self::ValueFbm(p) => p.set(&setter)?,
            Self::Voronoi(p) => p.set(&setter)?,
        };
        if recognized {
            Ok(())
        } else {
            Err(ParamError::UnknownKey {
                pattern,
                key: key.to_owned(),
            })
        }
    }
}

struct ParamSetter<'a> {
    key: &'a str,
    value: f64,
}

impl ParamSetter<'_> {
    fn range(&self, min: f64, max: f64) -> Result<f64, ParamError> {
        if !self.value.is_finite() {
            return Err(ParamError::NotFinite {
                key: self.key.to_owned(),
            });
        }
        if self.value < min || self.value > max {
            return Err(ParamError::OutOfRange {
                key: self.key.to_owned(),
                value: self.value,
                min,
                max,
            });
        }
        Ok(self.value)
    }
}

/// Keys accepted by `--param` for a pattern, in `--list-params` order.
pub fn parameter_keys(pattern: Pattern) -> &'static [&'static str] {
    match pattern {
        Pattern::Rings => &["frequency", "wobble", "wobble_harmonic", "twist", "phase"],
        Pattern::Tunnel => &[
            "depth",
            "near",
            "twist",
            "ripple_frequency",
            "ripple",
            "phase",
        ],
        Pattern::Rosette => &[
            "arms",
            "lobes",
            "radial_frequency",
            "lobe_amplitude",
            "phase",
        ],
        Pattern::Moire => &[
            "center1_u",
            "center1_v",
            "center2_u",
            "center2_v",
            "frequency1",
            "frequency2",
        ],
        Pattern::Waves => &[
            "frequency_u",
            "frequency_v",
            "angle",
            "mix_amplitude",
            "mix_frequency_u",
            "mix_frequency_v",
            "phase",
        ],
        Pattern::XorGrid => &["cell_divisor"],
        Pattern::LogSpiral => &["tightness", "arms"],
        Pattern::VortexTwist => &["alpha", "beta", "radial_frequency", "angular_frequency"],
        Pattern::Kaleidoscope => &["sectors", "frequency_a", "frequency_b"],
        Pattern::Starburst => &["sharpness", "density"],
        Pattern::DomainWarp => &["delta", "omega_x", "omega_y", "frequency_x", "frequency_y"],
        Pattern::Plasma => &["a", "b", "c", "d"],
        Pattern::Lissajous => &["mx", "my", "nx", "ny"],
        Pattern::DiamondRings => &["metric", "density"],
        Pattern::OrbitTrap => &["fold_u", "fold_v", "iterations", "kappa"],
        Pattern::SmoothMandelbrot => &[
            "center_u", "center_v", "scale", "rotation", "max_iter", "alpha",
        ],
        Pattern::JuliaSet => &["c_re", "c_im", "scale", "rotation", "max_iter", "alpha"],
        Pattern::BurningShip => &[
            "center_u", "center_v", "scale", "rotation", "max_iter", "alpha",
        ],
        Pattern::MandelboxFold => &[
            "sigma",
            "translate_u",
            "translate_v",
            "iterations",
            "beta",
            "rotation",
        ],
        Pattern::ApollonianInversion => &["a", "b", "r_inv", "iterations", "kappa", "rotation"],
        Pattern::SierpinskiFold => &["vertex_u", "vertex_v", "iterations", "gamma", "rotation"],
        Pattern::Newton => &["degree", "scale", "rotation", "max_iter", "alpha"],
        Pattern::Phoenix => &["c_re", "memory", "scale", "rotation", "max_iter", "alpha"],
        Pattern::ValueFbm => &["frequency", "octaves", "gain", "ridge", "bands"],
        Pattern::Voronoi => &["frequency", "jitter", "alpha", "beta"],
    }
}

/// Immutable `size x size` table of palette indices.
#[derive(Clone, Debug)]
pub struct SpatialLut {
    spec: LutSpec,
    indices: Vec<u16>,
}

impl SpatialLut {
    /// Wrap indices produced by [`fill_rows`].
    pub fn from_parts(spec: LutSpec, indices: Vec<u16>) -> Self {
        assert_eq!(indices.len(), spec.size.dimension().pow(2));
        Self { spec, indices }
    }

    pub fn spec(&self) -> LutSpec {
        self.spec
    }

    pub fn size(&self) -> LutSize {
        self.spec.size
    }

    pub fn indices(&self) -> &[u16] {
        &self.indices
    }

    /// Little-endian `u16` bytes for `GL_R16UI` uploads.
    pub fn as_bytes(&self) -> &[u8] {
        // `u16` has no padding, and this is how the buffer is uploaded to GL
        // on all targets acidengine supports (Linux, little endian).
        unsafe {
            std::slice::from_raw_parts(
                self.indices.as_ptr().cast::<u8>(),
                self.indices.len() * std::mem::size_of::<u16>(),
            )
        }
    }

    /// Index at a LUT coordinate. Coordinates are clamped to the table.
    pub fn index_at(&self, x: usize, y: usize) -> u16 {
        let n = self.spec.size.dimension();
        self.indices[y.min(n - 1) * n + x.min(n - 1)]
    }

    /// Number of entries; guaranteed equal to `size.dimension()`.
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Check the invariant that every LUT entry addresses a valid palette
    /// entry.
    pub fn validate(&self, palette_len: usize) -> Result<(), LutError> {
        if palette_len == 0 {
            return Err(LutError::EmptyPalette);
        }
        if let Some((at, value)) = self
            .indices
            .iter()
            .enumerate()
            .find(|(_, v)| **v as usize >= palette_len)
        {
            return Err(LutError::IndexOutOfBounds {
                at,
                index: *value,
                palette_len,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Error)]
pub enum LutError {
    #[error("palette must contain at least one entry")]
    EmptyPalette,
    #[error("LUT index {index} at position {at} exceeds palette length {palette_len}")]
    IndexOutOfBounds {
        at: usize,
        index: u16,
        palette_len: usize,
    },
}

/// Generate a LUT using the current Rayon pool.
///
/// When called from inside a `rayon::ThreadPool::install` / `spawn` closure
/// this uses that pool's threads, otherwise the global Rayon pool.
pub fn generate(spec: &LutSpec) -> SpatialLut {
    let n = spec.size.dimension();
    let mut indices = vec![0u16; n * n];
    indices
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(y, row)| fill_row(*spec, y, row, n));
    SpatialLut {
        spec: *spec,
        indices,
    }
}

/// Fill rows `y0..y1` of `indices` (an `n * n` buffer) so callers without
/// threads (the web build) can spread generation over several frames.
pub fn fill_rows(spec: &LutSpec, indices: &mut [u16], y0: usize, y1: usize) {
    let n = spec.size.dimension();
    for y in y0..y1 {
        fill_row(*spec, y, &mut indices[y * n..(y + 1) * n], n);
    }
}

/// Valid `--param` range of `key` for `pattern`, read from the same
/// validation `set` performs (an out-of-range probe reports its bounds).
pub fn parameter_range(pattern: Pattern, key: &str) -> Option<(f64, f64)> {
    match PatternParams::from_seed(pattern, 0).set(key, f64::MAX) {
        Err(ParamError::OutOfRange { min, max, .. }) => Some((min, max)),
        _ => None,
    }
}

/// Single-threaded reference implementation, used by benchmarks and tests.
pub fn generate_single(spec: &LutSpec) -> SpatialLut {
    let n = spec.size.dimension();
    let mut indices = vec![0u16; n * n];
    for (y, row) in indices.chunks_mut(n).enumerate() {
        fill_row(*spec, y, row, n);
    }
    SpatialLut {
        spec: *spec,
        indices,
    }
}

/// Cancellable generation used by the background worker. Cancellation is
/// checked between rows, so superseded 4096 LUTs stop quickly instead of
/// delaying the newest request.
pub fn generate_cancellable(spec: &LutSpec, cancel: &AtomicBool) -> Option<SpatialLut> {
    let n = spec.size.dimension();
    let mut indices = vec![0u16; n * n];
    indices.par_chunks_mut(n).enumerate().for_each(|(y, row)| {
        if !cancel.load(Ordering::Relaxed) {
            fill_row(*spec, y, row, n);
        }
    });
    if cancel.load(Ordering::Relaxed) {
        None
    } else {
        Some(SpatialLut {
            spec: *spec,
            indices,
        })
    }
}

fn fill_row(spec: LutSpec, y: usize, row: &mut [u16], n: usize) {
    for (x, slot) in row.iter_mut().enumerate() {
        let phase = pattern_phase(spec.params, x, y, n);
        // phase is finite for all generators; rem_euclid also protects against
        // floating point drift at the wrap boundary.
        let scaled = phase.rem_euclid(1.0) * n as f64;
        let idx = (scaled as usize).min(n - 1);
        *slot = idx as u16;
    }
}

/// Deterministic phase field in (effectively) `[0, 1)`.
fn pattern_phase(params: PatternParams, x: usize, y: usize, n: usize) -> f64 {
    let inv = 1.0 / n as f64;
    let fx = (x as f64 + 0.5) * inv;
    let fy = (y as f64 + 0.5) * inv;
    let u = fx * 2.0 - 1.0;
    let v = fy * 2.0 - 1.0;
    let r = (u * u + v * v).sqrt();
    let theta = v.atan2(u);

    match params {
        PatternParams::Rings(p) => {
            // Angular multipliers are rounded: a fractional one jumps across the
            // atan2 seam (negative u axis).
            let wobble = 1.0 + p.wobble * (theta * p.wobble_harmonic.round() + p.phase * TAU).sin();
            r * wobble * p.frequency + p.twist.round() * theta / TAU + p.phase
        }
        PatternParams::Tunnel(p) => {
            p.twist.round() * theta / TAU
                + p.depth / (r + p.near)
                + p.ripple * (r * p.ripple_frequency - theta).sin()
                + p.phase
        }
        PatternParams::Rosette(p) => {
            p.arms.round() * theta / TAU
                + r * p.radial_frequency
                + p.lobe_amplitude * (p.lobes * r * PI + p.phase * TAU).sin()
        }
        PatternParams::Moire(p) => {
            // Dual-centre moire: two offset ring emitters interfere.
            let d1 = ((u - p.u1).powi(2) + (v - p.v1).powi(2)).sqrt();
            let d2 = ((u - p.u2).powi(2) + (v - p.v2).powi(2)).sqrt();
            p.f1 * d1 + p.f2 * d2
        }
        PatternParams::Waves(p) => {
            let a = u * p.frequency_u * p.angle.cos() + v * p.frequency_v * p.angle.sin();
            let b =
                p.mix_amplitude * (u * p.mix_frequency_u - v * p.mix_frequency_v + p.phase).sin();
            a + b
        }
        PatternParams::XorGrid(p) => {
            // The classic XOR texture: palette index = (gx ^ gy) over square
            // cells, which draws nested Sierpinski-like blocks. The seed only
            // picks a bit pattern xor-ed in, shifting which blocks light up.
            let cell = ((n as f64 / p.cell_divisor).round() as usize).max(1);
            let cells = n.div_ceil(cell).next_power_of_two();
            let value = (x / cell) ^ (y / cell) ^ (p.seed as usize & (cells - 1));
            (value & (cells - 1)) as f64 / cells as f64
        }
        PatternParams::LogSpiral(p) => {
            // Constant-angle spiral: palette offsets act as a continuous zoom
            // because phase is linear in ln(r).
            (p.tightness * r.max(1e-4).ln() + p.arms.round() * theta) / TAU
        }
        PatternParams::Vortex(p) => {
            let twisted = theta + p.alpha / (1.0 + p.beta * r * r);
            0.5 + 0.5 * (p.radial_freq * r + p.angular_freq.round() * twisted).sin()
        }
        PatternParams::Kaleidoscope(p) => {
            let sectors = p.sectors.round().max(1.0);
            let sector = TAU / sectors;
            let phi = ((theta + PI).rem_euclid(sector) - PI / sectors).abs();
            (p.freq_a * r * phi.cos() + p.freq_b * r * phi.sin()).rem_euclid(1.0)
        }
        PatternParams::Starburst(p) => {
            (theta / PI).abs().powf(p.sharpness) * (p.density * r).rem_euclid(1.0)
        }
        PatternParams::DomainWarp(p) => {
            let warped_u = u + p.delta * (p.omega_y * v).sin();
            let warped_v = v + p.delta * (p.omega_x * u).cos();
            (0.5 + 0.5 * (p.kx * warped_u).sin() * (p.ky * warped_v).cos()).clamp(0.0, 1.0)
        }
        PatternParams::Plasma(p) => {
            let s = (p.a * u).sin() + (p.b * v).cos() + (p.c * (u + v)).sin() + (p.d * r).cos();
            ((s + 4.0) / 8.0).clamp(0.0, 1.0)
        }
        PatternParams::Lissajous(p) => {
            0.5 + 0.5 * (p.mx * (p.nx * u).sin() + p.my * (p.ny * v).cos()).sin()
        }
        PatternParams::Diamond(p) => {
            let au = u.abs();
            let av = v.abs();
            let distance = match p.metric {
                DiamondMetric::Lp(exponent) => {
                    (au.powf(exponent) + av.powf(exponent)).powf(1.0 / exponent)
                }
                DiamondMetric::Chebyshev => au.max(av),
            };
            (p.density * distance).rem_euclid(1.0)
        }
        PatternParams::Orbit(p) => {
            let mut x = u;
            let mut y = v;
            let mut trap = f64::INFINITY;
            for _ in 0..p.iterations {
                x = x.abs() - p.fold_u;
                y = y.abs() - p.fold_v;
                trap = trap.min((x * x + y * y).sqrt());
            }
            (p.kappa * trap).rem_euclid(1.0)
        }
        PatternParams::Mandelbrot(p) => {
            let (ru, rv) = rotate_uv(u, v, p.rotation);
            escape_phase(
                0.0,
                0.0,
                p.center_u + p.scale * ru,
                p.center_v + p.scale * rv,
                p.max_iter,
                p.alpha,
                false,
            )
        }
        PatternParams::Julia(p) => {
            let (ru, rv) = rotate_uv(u, v, p.rotation);
            escape_phase(
                p.scale * ru,
                p.scale * rv,
                p.c_re,
                p.c_im,
                p.max_iter,
                p.alpha,
                false,
            )
        }
        PatternParams::BurningShip(p) => {
            let (ru, rv) = rotate_uv(u, v, p.rotation);
            escape_phase(
                0.0,
                0.0,
                p.center_u + p.scale * ru,
                p.center_v + p.scale * rv,
                p.max_iter,
                p.alpha,
                true,
            )
        }
        PatternParams::Mandelbox(p) => {
            let (mut x, mut y) = rotate_uv(u, v, p.rotation);
            let mut trap = f64::INFINITY;
            let mut escape = None;
            for n in 1..=p.iterations {
                // Periodic box fold (fold limit 1.0).
                x = box_fold(x, 1.0);
                y = box_fold(y, 1.0);
                // Sphere fold with r_min = 0.5, r_max = 1.0.
                let rho2 = x * x + y * y;
                if rho2 < 0.25 {
                    x *= 4.0;
                    y *= 4.0;
                } else if rho2 < 1.0 {
                    let k = 1.0 / rho2.max(1e-9);
                    x *= k;
                    y *= k;
                }
                x = (p.sigma * x + p.translate[0]).clamp(-1e6, 1e6);
                y = (p.sigma * y + p.translate[1]).clamp(-1e6, 1e6);

                let radius = (x * x + y * y).sqrt();
                trap = trap.min(radius);
                // A small escape radius turns the fold orbit into clean bands;
                // waiting for a large radius leaves the field dominated by
                // chaotic final positions.
                if escape.is_none() && radius > 2.0 {
                    escape = Some(n as f64 + 1.0 - radius.ln().ln() / std::f64::consts::LN_2);
                }
            }
            let phase = match escape {
                Some(nu) => p.beta * nu,
                // Interior: minimum orbit-trap radius, which traces the fold
                // structure instead of flat-lining the whole set.
                None => p.beta * (p.iterations as f64 + trap),
            };
            phase.rem_euclid(1.0)
        }
        PatternParams::Apollonian(p) => {
            let (mut x, mut y) = rotate_uv(u, v, p.rotation);
            let cell = 2.0 * p.r_inv;
            let mut dmin = f64::INFINITY;
            for _ in 0..p.iterations {
                let dx = x - p.a;
                let dy = y - p.b;
                let d2 = dx * dx + dy * dy;
                let d = d2.sqrt();
                dmin = dmin.min(d).min((d - p.r_inv).abs());
                // Invert across the circle, then fold into a fundamental cell
                // so the next pass meets a different tangent circle.
                let k = (p.r_inv * p.r_inv / d2.max(1e-12)).min(1e6);
                x = p.a + dx * k;
                y = p.b + dy * k;
                x = p.a + fold_into_cell(x - p.a, cell);
                y = p.b + fold_into_cell(y - p.b, cell);
            }
            (p.kappa * dmin).rem_euclid(1.0)
        }
        PatternParams::Sierpinski(p) => {
            let (mut x, mut y) = rotate_uv(u, v, p.rotation);
            let mut trap = f64::INFINITY;
            for i in 0..p.iterations {
                // Reflections across the lines u + v = 0 and u - v = 0.
                if x + y < 0.0 {
                    let nx = -y;
                    let ny = -x;
                    x = nx;
                    y = ny;
                }
                if x - y < 0.0 {
                    std::mem::swap(&mut x, &mut y);
                }
                // Normalise by the outward scale so every fold level traps
                // distances on the same scale. Only the origin is used: adding
                // the fold axes would turn the whole axis band into one flat
                // palette index.
                let scale = (1u32 << i) as f64;
                let radius = (x * x + y * y).sqrt();
                trap = trap.min(radius / scale);
                x = 2.0 * x - p.vertex_u;
                y = 2.0 * y - p.vertex_v;
            }
            (p.gamma * trap).rem_euclid(1.0)
        }
        PatternParams::Newton(p) => {
            let (ru, rv) = rotate_uv(u, v, p.rotation);
            newton_phase(p.scale * ru, p.scale * rv, p.degree, p.max_iter, p.alpha)
        }
        PatternParams::Phoenix(p) => {
            let (ru, rv) = rotate_uv(u, v, p.rotation);
            phoenix_phase(
                p.scale * ru,
                p.scale * rv,
                p.c_re,
                p.memory,
                p.max_iter,
                p.alpha,
            )
        }
        PatternParams::ValueFbm(p) => {
            let (mut x, mut y) = (u * p.frequency, v * p.frequency);
            let (mut amp, mut sum, mut norm) = (1.0, 0.0, 0.0);
            for o in 0..p.octaves {
                let n = value_noise(x, y, p.seed ^ u64::from(o));
                // Blend smooth noise with its ridged (1 - |2n - 1|) form.
                sum += amp * (n + p.ridge * ((1.0 - (2.0 * n - 1.0).abs()) - n));
                norm += amp;
                amp *= p.gain;
                x = x * 2.0 + 17.3;
                y = y * 2.0 - 9.1;
            }
            (p.bands * sum / norm).rem_euclid(1.0)
        }
        PatternParams::Voronoi(p) => {
            let (x, y) = (u * p.frequency, v * p.frequency);
            let (ix, iy) = (x.floor() as i64, y.floor() as i64);
            let (mut f1, mut f2) = (f64::INFINITY, f64::INFINITY);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (cx, cy) = (ix + dx, iy + dy);
                    let px = cx as f64 + 0.5 + p.jitter * (hash2(cx, cy, p.seed) - 0.5);
                    let py = cy as f64 + 0.5 + p.jitter * (hash2(cx, cy, p.seed ^ 1) - 0.5);
                    let d = ((x - px).powi(2) + (y - py).powi(2)).sqrt();
                    if d < f1 {
                        f2 = f1;
                        f1 = d;
                    } else if d < f2 {
                        f2 = d;
                    }
                }
            }
            (p.alpha * f1 + p.beta * (f2 - f1)).rem_euclid(1.0)
        }
    }
}

/// Smooth (renormalised) escape-time phase shared by the Mandelbrot, Julia and
/// Burning Ship fields. `burning` takes absolute values of both components
/// before squaring.
fn escape_phase(
    z_re: f64,
    z_im: f64,
    c_re: f64,
    c_im: f64,
    max_iter: u32,
    alpha: f64,
    burning: bool,
) -> f64 {
    const ESCAPE_RADIUS_SQ: f64 = 65536.0; // R = 256 for smooth renormalisation
    let mut zr = z_re;
    let mut zi = z_im;
    for n in 1..=max_iter {
        let (nr, ni) = if burning {
            let ar = zr.abs();
            let ai = zi.abs();
            (ar * ar - ai * ai + c_re, 2.0 * ar * ai + c_im)
        } else {
            (zr * zr - zi * zi + c_re, 2.0 * zr * zi + c_im)
        };
        zr = nr;
        zi = ni;
        let mag_sq = zr * zr + zi * zi;
        if mag_sq > ESCAPE_RADIUS_SQ {
            let log_zn = 0.5 * mag_sq.ln();
            let nu = n as f64 + 1.0 - log_zn.ln() / std::f64::consts::LN_2;
            return (alpha * nu).rem_euclid(1.0);
        }
    }
    // Interior points never escape; use the final orbit magnitude as a
    // secondary field instead of flattening the set to one palette index.
    let mag = (zr * zr + zi * zi).sqrt().min(4.0);
    (alpha * (max_iter as f64 + 0.25 + 6.0 * mag)).rem_euclid(1.0)
}

/// Newton basins of z^degree - 1: phase combines the converged root with a
/// banded iteration count.
fn newton_phase(mut zr: f64, mut zi: f64, degree: u32, max_iter: u32, alpha: f64) -> f64 {
    let n = degree as f64;
    let mut iters = 0;
    for k in 1..=max_iter {
        // pow = z^(degree - 1), f = z^degree - 1, step = f / (degree * pow).
        let (mut pr, mut pi) = (1.0, 0.0);
        for _ in 1..degree {
            (pr, pi) = (pr * zr - pi * zi, pr * zi + pi * zr);
        }
        let (fr, fi) = (pr * zr - pi * zi - 1.0, pr * zi + pi * zr);
        let (dr, di) = (n * pr, n * pi);
        let d2 = (dr * dr + di * di).max(1e-18);
        let (qr, qi) = ((fr * dr + fi * di) / d2, (fi * dr - fr * di) / d2);
        zr -= qr;
        zi -= qi;
        iters = k;
        if qr * qr + qi * qi < 1e-12 {
            break;
        }
    }
    let root = ((zi.atan2(zr) / TAU * n).round() as i64).rem_euclid(i64::from(degree));
    root as f64 / n + alpha * f64::from(iters)
}

/// Smooth escape time of the Phoenix map z' = z^2 + c + memory * z_prev.
fn phoenix_phase(
    mut zr: f64,
    mut zi: f64,
    c_re: f64,
    memory: f64,
    max_iter: u32,
    alpha: f64,
) -> f64 {
    let (mut qr, mut qi) = (0.0, 0.0);
    for n in 1..=max_iter {
        let (nr, ni) = (
            zr * zr - zi * zi + c_re + memory * qr,
            2.0 * zr * zi + memory * qi,
        );
        (qr, qi, zr, zi) = (zr, zi, nr, ni);
        let mag_sq = zr * zr + zi * zi;
        if mag_sq > 65536.0 {
            let nu = n as f64 + 1.0 - (0.5 * mag_sq.ln()).ln() / std::f64::consts::LN_2;
            return (alpha * nu).rem_euclid(1.0);
        }
    }
    let mag = (zr * zr + zi * zi).sqrt().min(4.0);
    (alpha * (max_iter as f64 + 0.25 + 6.0 * mag)).rem_euclid(1.0)
}

/// Deterministic lattice hash in [0, 1).
fn hash2(ix: i64, iy: i64, seed: u64) -> f64 {
    seed_unit(
        seed ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (iy as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
    )
}

/// Bilinear value noise with smoothstep interpolation, in [0, 1).
fn value_noise(x: f64, y: f64, seed: u64) -> f64 {
    let (ix, iy) = (x.floor(), y.floor());
    let (fx, fy) = (x - ix, y - iy);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (ix, iy) = (ix as i64, iy as i64);
    let top = hash2(ix, iy, seed) * (1.0 - sx) + hash2(ix + 1, iy, seed) * sx;
    let bot = hash2(ix, iy + 1, seed) * (1.0 - sx) + hash2(ix + 1, iy + 1, seed) * sx;
    top * (1.0 - sy) + bot * sy
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct NewtonParams {
    degree: u32,
    scale: f64,
    rotation: f64,
    max_iter: u32,
    alpha: f64,
}

impl NewtonParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            degree: 3 + ((seed_unit(seed ^ 0x4E57_0001) * 4.0) as u32).min(3),
            scale: seeded_range(seed, 0x4E57_0002, 1.3, 1.8),
            rotation: seeded_range(seed, 0x4E57_0003, 0.0, TAU),
            max_iter: 48,
            alpha: seeded_range(seed, 0x4E57_0004, 0.03, 0.08),
        }
    }

    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "degree" => self.degree = s.range(3.0, 8.0)?.round() as u32,
            "scale" => self.scale = s.range(0.001, 8.0)?,
            "rotation" => self.rotation = s.range(-TAU, TAU)?,
            "max_iter" => self.max_iter = s.range(8.0, 4096.0)?.round() as u32,
            "alpha" => self.alpha = s.range(0.0001, 4.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PhoenixParams {
    c_re: f64,
    memory: f64,
    scale: f64,
    rotation: f64,
    max_iter: u32,
    alpha: f64,
}

impl PhoenixParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            c_re: seeded_range(seed, 0x5048_0001, 0.50, 0.60),
            memory: seeded_range(seed, 0x5048_0002, -0.55, -0.45),
            scale: seeded_range(seed, 0x5048_0003, 1.2, 1.6),
            rotation: seeded_range(seed, 0x5048_0004, 0.0, TAU),
            max_iter: 80,
            alpha: seeded_range(seed, 0x5048_0005, 0.05, 0.14),
        }
    }

    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "c_re" => self.c_re = s.range(-2.0, 2.0)?,
            "memory" => self.memory = s.range(-1.0, 1.0)?,
            "scale" => self.scale = s.range(0.001, 8.0)?,
            "rotation" => self.rotation = s.range(-TAU, TAU)?,
            "max_iter" => self.max_iter = s.range(8.0, 4096.0)?.round() as u32,
            "alpha" => self.alpha = s.range(0.0001, 4.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct FbmParams {
    seed: u64,
    frequency: f64,
    octaves: u32,
    gain: f64,
    ridge: f64,
    bands: f64,
}

impl FbmParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            seed: splitmix64(seed ^ 0x4642_0000),
            frequency: seeded_range(seed, 0x4642_0001, 1.0, 2.0),
            octaves: 5,
            gain: seeded_range(seed, 0x4642_0002, 0.45, 0.6),
            ridge: seeded_range(seed, 0x4642_0003, 0.0, 1.0),
            bands: seeded_range(seed, 0x4642_0004, 0.8, 1.6),
        }
    }

    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "frequency" => self.frequency = s.range(0.1, 32.0)?,
            "octaves" => self.octaves = s.range(1.0, 10.0)?.round() as u32,
            "gain" => self.gain = s.range(0.0, 1.0)?,
            "ridge" => self.ridge = s.range(0.0, 1.0)?,
            "bands" => self.bands = s.range(0.0, 16.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct VoronoiParams {
    seed: u64,
    frequency: f64,
    jitter: f64,
    alpha: f64,
    beta: f64,
}

impl VoronoiParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            seed: splitmix64(seed ^ 0x564F_0000),
            frequency: seeded_range(seed, 0x564F_0001, 2.0, 3.5),
            jitter: seeded_range(seed, 0x564F_0002, 0.7, 1.0),
            alpha: seeded_range(seed, 0x564F_0003, 0.3, 0.7),
            beta: seeded_range(seed, 0x564F_0004, 0.6, 1.4),
        }
    }

    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "frequency" => self.frequency = s.range(0.5, 64.0)?,
            "jitter" => self.jitter = s.range(0.0, 1.0)?,
            "alpha" => self.alpha = s.range(0.0, 16.0)?,
            "beta" => self.beta = s.range(0.0, 16.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

fn rotate_uv(u: f64, v: f64, radians: f64) -> (f64, f64) {
    let (sin, cos) = radians.sin_cos();
    (u * cos - v * sin, u * sin + v * cos)
}

fn box_fold(x: f64, limit: f64) -> f64 {
    if x > limit {
        2.0 * limit - x
    } else if x < -limit {
        -2.0 * limit - x
    } else {
        x
    }
}

/// Triangle-wave fold of `t` into `[0, width]`.
fn fold_into_cell(t: f64, width: f64) -> f64 {
    let m = t.rem_euclid(2.0 * width);
    if m > width {
        2.0 * width - m
    } else {
        m
    }
}

// ---------------------------------------------------------------------------
// Seed-parameterised presets for the pattern bank. Each preset keeps the
// formula's documented tunables explicit; the seed selects a deterministic
// variation so the same pattern name still yields repeatable LUTs. Fields are
// resolved once per LUT, then optionally overridden by `--param`.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct RingsParams {
    frequency: f64,
    wobble: f64,
    wobble_harmonic: f64,
    twist: f64,
    phase: f64,
}

impl RingsParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            frequency: 5.0 + 7.0 * seed_unit(seed ^ 0x1357_9BDF_2468_ACE0),
            wobble: 0.08,
            wobble_harmonic: 3.0,
            twist: 1.0,
            phase: seed_unit(seed ^ 0xA5A5_5A5A_1234_5678),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TunnelParams {
    depth: f64,
    near: f64,
    twist: f64,
    ripple_frequency: f64,
    ripple: f64,
    phase: f64,
}

impl TunnelParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            depth: 0.12 + 0.10 * seed_unit(seed ^ 0xA5A5_5A5A_1234_5678),
            near: 0.02,
            twist: 1.0,
            ripple_frequency: 6.0,
            ripple: 0.6,
            phase: seed_unit(seed ^ 0x1357_9BDF_2468_ACE0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RosetteParams {
    arms: f64,
    lobes: f64,
    radial_frequency: f64,
    lobe_amplitude: f64,
    phase: f64,
}

impl RosetteParams {
    fn from_seed(seed: u64) -> Self {
        let r1 = seed_unit(seed ^ 0xA5A5_5A5A_1234_5678);
        let r2 = seed_unit(seed ^ 0x1357_9BDF_2468_ACE0);
        let r3 = seed_unit(seed ^ 0xFEED_FACE_CAFE_BEEF);
        Self {
            arms: 5.0 + (r1 * 5.0).floor(),
            lobes: 2.0 + (r2 * 4.0).floor(),
            radial_frequency: 2.0 + 2.0 * r3,
            lobe_amplitude: 0.35,
            phase: r3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct WavesParams {
    frequency_u: f64,
    frequency_v: f64,
    angle: f64,
    mix_amplitude: f64,
    mix_frequency_u: f64,
    mix_frequency_v: f64,
    phase: f64,
}

impl WavesParams {
    fn from_seed(seed: u64) -> Self {
        let r1 = seed_unit(seed ^ 0xA5A5_5A5A_1234_5678);
        let r2 = seed_unit(seed ^ 0x1357_9BDF_2468_ACE0);
        let r3 = seed_unit(seed ^ 0xFEED_FACE_CAFE_BEEF);
        Self {
            frequency_u: 6.0 + 4.0 * r2,
            frequency_v: 5.0 + 3.0 * r3,
            angle: r1 * TAU,
            mix_amplitude: 1.6,
            mix_frequency_u: 3.0 + 2.0 * r1,
            mix_frequency_v: 2.0 + 2.0 * r2,
            phase: r3 * TAU,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct XorGridParams {
    cell_divisor: f64,
    seed: u64,
}

impl XorGridParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            cell_divisor: 48.0,
            seed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LogSpiralParams {
    /// Radial tightness k.
    tightness: f64,
    /// Arm count m.
    arms: f64,
}

impl LogSpiralParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            tightness: seeded_range(seed, 0x4C53_0001, 4.0, 8.0),
            arms: 3.0 + seeded_range(seed, 0x4C53_0002, 0.0, 4.0).floor(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct VortexParams {
    alpha: f64,
    beta: f64,
    radial_freq: f64,
    angular_freq: f64,
}

impl VortexParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            alpha: seeded_range(seed, 0x564F_0001, 3.5, 6.5),
            beta: seeded_range(seed, 0x564F_0002, 1.0, 2.5),
            radial_freq: seeded_range(seed, 0x564F_0003, 8.0, 16.0),
            angular_freq: 3.0 + seeded_range(seed, 0x564F_0004, 0.0, 4.0).floor(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct KaleidoscopeParams {
    sectors: f64,
    freq_a: f64,
    freq_b: f64,
}

impl KaleidoscopeParams {
    fn from_seed(seed: u64) -> Self {
        let sectors =
            [5.0, 6.0, 8.0, 12.0][((seed_unit(seed ^ 0x4B41_0001) * 4.0) as usize).min(3)];
        Self {
            sectors,
            freq_a: seeded_range(seed, 0x4B41_0002, 5.0, 12.0),
            freq_b: seeded_range(seed, 0x4B41_0003, 5.0, 12.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct StarburstParams {
    sharpness: f64,
    density: f64,
}

impl StarburstParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            sharpness: if seed_unit(seed ^ 0x5354_0001) < 0.5 {
                0.45
            } else {
                2.2
            },
            density: seeded_range(seed, 0x5354_0002, 3.0, 9.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct DualMoireParams {
    u1: f64,
    v1: f64,
    u2: f64,
    v2: f64,
    f1: f64,
    f2: f64,
}

impl DualMoireParams {
    fn from_seed(seed: u64) -> Self {
        let angle1 = seed_unit(seed ^ 0x4D4F_0001) * TAU;
        let angle2 = angle1 + PI * (0.6 + seed_unit(seed ^ 0x4D4F_0002) * 0.8);
        let radius1 = 0.35 + seed_unit(seed ^ 0x4D4F_0003) * 0.3;
        let radius2 = 0.35 + seed_unit(seed ^ 0x4D4F_0004) * 0.3;
        Self {
            u1: angle1.cos() * radius1,
            v1: angle1.sin() * radius1,
            u2: angle2.cos() * radius2,
            v2: angle2.sin() * radius2,
            f1: seeded_range(seed, 0x4D4F_0005, 10.0, 24.0),
            f2: seeded_range(seed, 0x4D4F_0006, 10.0, 24.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct DomainWarpParams {
    delta: f64,
    omega_x: f64,
    omega_y: f64,
    kx: f64,
    ky: f64,
}

impl DomainWarpParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            delta: seeded_range(seed, 0x444F_0001, 0.2, 0.4),
            omega_x: seeded_range(seed, 0x444F_0002, 2.0, 5.0),
            omega_y: seeded_range(seed, 0x444F_0003, 2.0, 5.0),
            kx: seeded_range(seed, 0x444F_0004, 5.0, 12.0),
            ky: seeded_range(seed, 0x444F_0005, 5.0, 12.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PlasmaParams {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
}

impl PlasmaParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            a: seeded_range(seed, 0x504C_0001, 2.0, 8.0),
            b: seeded_range(seed, 0x504C_0002, 2.0, 8.0),
            c: seeded_range(seed, 0x504C_0003, 2.0, 8.0),
            d: seeded_range(seed, 0x504C_0004, 2.0, 8.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LissajousParams {
    mx: f64,
    my: f64,
    nx: f64,
    ny: f64,
}

impl LissajousParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            mx: seeded_range(seed, 0x4C49_0001, 1.0, 3.0),
            my: seeded_range(seed, 0x4C49_0002, 1.0, 3.0),
            nx: 2.0 + seeded_range(seed, 0x4C49_0003, 0.0, 4.0).floor(),
            ny: 2.0 + seeded_range(seed, 0x4C49_0004, 0.0, 4.0).floor(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum DiamondMetric {
    Lp(f64),
    Chebyshev,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct DiamondParams {
    metric: DiamondMetric,
    density: f64,
}

impl DiamondParams {
    fn from_seed(seed: u64) -> Self {
        let selector = (seed_unit(seed ^ 0x4449_0001) * 4.0).floor() as usize;
        let metric = match selector {
            0 => DiamondMetric::Lp(1.0),
            1 => DiamondMetric::Lp(2.0),
            2 => DiamondMetric::Lp(6.0),
            _ => DiamondMetric::Chebyshev,
        };
        Self {
            metric,
            density: seeded_range(seed, 0x4449_0002, 3.5, 9.5),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct OrbitTrapParams {
    fold_u: f64,
    fold_v: f64,
    iterations: u32,
    kappa: f64,
}

impl OrbitTrapParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            fold_u: seeded_range(seed, 0x4F52_0001, 0.15, 0.7),
            fold_v: seeded_range(seed, 0x4F52_0002, 0.15, 0.7),
            iterations: 3 + (seed_unit(seed ^ 0x4F52_0003) * 3.0).floor() as u32,
            kappa: seeded_range(seed, 0x4F52_0004, 5.0, 15.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MandelbrotParams {
    center_u: f64,
    center_v: f64,
    scale: f64,
    rotation: f64,
    max_iter: u32,
    alpha: f64,
}

impl MandelbrotParams {
    fn from_seed(seed: u64) -> Self {
        // Three classic deep zooms plus the whole set. The whole set is last so
        // the default seed (1) opens on the recognisable silhouette rather than
        // a mostly-flat cusp window.
        const WINDOWS: [(f64, f64, f64); 4] = [
            (0.27, 0.005, 0.12),
            (-0.745, 0.11, 0.32),
            (-1.25, 0.02, 0.35),
            (-0.6, 0.0, 1.45),
        ];
        let idx = ((seed_unit(seed ^ 0x4D42_0001) * 4.0) as usize).min(3);
        let (center_u, center_v, scale) = WINDOWS[idx];
        Self {
            center_u,
            center_v,
            scale: scale * seeded_range(seed, 0x4D42_0002, 0.85, 1.15),
            rotation: seeded_range(seed, 0x4D42_0003, -0.5, 0.5),
            max_iter: [64, 96, 128][((seed_unit(seed ^ 0x4D42_0004) * 3.0) as usize).min(2)],
            alpha: seeded_range(seed, 0x4D42_0005, 0.05, 0.14),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct JuliaParams {
    c_re: f64,
    c_im: f64,
    scale: f64,
    rotation: f64,
    max_iter: u32,
    alpha: f64,
}

impl JuliaParams {
    fn from_seed(seed: u64) -> Self {
        // Fatou-dust to dendrite to connected-spiral constants.
        const SEEDS: [(f64, f64); 5] = [
            (-0.8, 0.156),
            (-0.4, 0.6),
            (0.285, 0.01),
            (-0.701_76, -0.384_2),
            (0.355, 0.355),
        ];
        let idx = ((seed_unit(seed ^ 0x4A55_0001) * 5.0) as usize).min(4);
        let (c_re, c_im) = SEEDS[idx];
        Self {
            c_re,
            c_im,
            scale: seeded_range(seed, 0x4A55_0002, 1.2, 1.55),
            rotation: seeded_range(seed, 0x4A55_0003, 0.0, TAU),
            max_iter: [64, 96][((seed_unit(seed ^ 0x4A55_0004) * 2.0) as usize).min(1)],
            alpha: seeded_range(seed, 0x4A55_0005, 0.05, 0.14),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BurningShipParams {
    center_u: f64,
    center_v: f64,
    scale: f64,
    rotation: f64,
    max_iter: u32,
    alpha: f64,
}

impl BurningShipParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            center_u: -0.5 + seeded_range(seed, 0x4253_0001, -0.12, 0.12),
            center_v: -0.45 + seeded_range(seed, 0x4253_0002, -0.10, 0.10),
            scale: seeded_range(seed, 0x4253_0003, 1.6, 2.1),
            // Screen-space v already grows downward, which is the upright ship
            // orientation; a small rotation keeps presets distinct.
            rotation: seeded_range(seed, 0x4253_0004, -0.25, 0.25),
            max_iter: [64, 96][((seed_unit(seed ^ 0x4253_0005) * 2.0) as usize).min(1)],
            alpha: seeded_range(seed, 0x4253_0006, 0.05, 0.14),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MandelboxParams {
    sigma: f64,
    translate: [f64; 2],
    iterations: u32,
    beta: f64,
    rotation: f64,
}

impl MandelboxParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            sigma: seeded_range(seed, 0x4D42_1001, 1.5, 2.2),
            translate: [
                seeded_range(seed, 0x4D42_1002, -0.3, 0.3),
                seeded_range(seed, 0x4D42_1003, -0.3, 0.3),
            ],
            iterations: 8 + (seed_unit(seed ^ 0x4D42_1004) * 5.0).floor() as u32,
            beta: seeded_range(seed, 0x4D42_1005, 0.08, 0.22),
            rotation: seeded_range(seed, 0x4D42_1006, 0.0, TAU),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ApollonianParams {
    a: f64,
    b: f64,
    r_inv: f64,
    iterations: u32,
    kappa: f64,
    rotation: f64,
}

impl ApollonianParams {
    fn from_seed(seed: u64) -> Self {
        Self {
            a: seeded_range(seed, 0x4150_0001, -0.25, 0.25),
            b: seeded_range(seed, 0x4150_0002, -0.25, 0.25),
            r_inv: seeded_range(seed, 0x4150_0003, 0.3, 0.65),
            iterations: 5 + (seed_unit(seed ^ 0x4150_0004) * 4.0).floor() as u32,
            kappa: seeded_range(seed, 0x4150_0005, 8.0, 22.0),
            rotation: seeded_range(seed, 0x4150_0006, 0.0, TAU),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SierpinskiParams {
    vertex_u: f64,
    vertex_v: f64,
    iterations: u32,
    gamma: f64,
    rotation: f64,
}

impl SierpinskiParams {
    fn from_seed(seed: u64) -> Self {
        let vertex_angle = seed_unit(seed ^ 0x5349_0001) * TAU;
        let vertex_radius = seeded_range(seed, 0x5349_0002, 0.4, 1.1);
        Self {
            vertex_u: vertex_angle.cos() * vertex_radius,
            vertex_v: vertex_angle.sin() * vertex_radius,
            iterations: 4 + (seed_unit(seed ^ 0x5349_0003) * 3.0).floor() as u32,
            gamma: seeded_range(seed, 0x5349_0004, 1.8, 5.5),
            rotation: seeded_range(seed, 0x5349_0005, 0.0, TAU),
        }
    }
}

// ---------------------------------------------------------------------------
// `--param` setters. Keys are canonical snake_case names listed by
// `parameter_keys`; ranges keep every field numerically safe for a LUT.
// ---------------------------------------------------------------------------

impl RingsParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "frequency" => self.frequency = s.range(0.5, 64.0)?,
            "wobble" => self.wobble = s.range(0.0, 1.0)?,
            "wobble_harmonic" => self.wobble_harmonic = s.range(0.0, 32.0)?,
            "twist" => self.twist = s.range(-8.0, 8.0)?,
            "phase" => self.phase = s.range(0.0, 1.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl TunnelParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "depth" => self.depth = s.range(0.0, 2.0)?,
            "near" => self.near = s.range(0.001, 1.0)?,
            "twist" => self.twist = s.range(-8.0, 8.0)?,
            "ripple_frequency" => self.ripple_frequency = s.range(0.0, 32.0)?,
            "ripple" => self.ripple = s.range(0.0, 4.0)?,
            "phase" => self.phase = s.range(0.0, 1.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl RosetteParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "arms" => self.arms = s.range(1.0, 32.0)?,
            "lobes" => self.lobes = s.range(1.0, 24.0)?,
            "radial_frequency" => self.radial_frequency = s.range(0.0, 16.0)?,
            "lobe_amplitude" => self.lobe_amplitude = s.range(0.0, 4.0)?,
            "phase" => self.phase = s.range(0.0, 1.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl DualMoireParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "center1_u" => self.u1 = s.range(-2.0, 2.0)?,
            "center1_v" => self.v1 = s.range(-2.0, 2.0)?,
            "center2_u" => self.u2 = s.range(-2.0, 2.0)?,
            "center2_v" => self.v2 = s.range(-2.0, 2.0)?,
            "frequency1" => self.f1 = s.range(0.0, 64.0)?,
            "frequency2" => self.f2 = s.range(0.0, 64.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl WavesParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "frequency_u" => self.frequency_u = s.range(0.0, 64.0)?,
            "frequency_v" => self.frequency_v = s.range(0.0, 64.0)?,
            "angle" => self.angle = s.range(0.0, TAU)?,
            "mix_amplitude" => self.mix_amplitude = s.range(0.0, 8.0)?,
            "mix_frequency_u" => self.mix_frequency_u = s.range(-64.0, 64.0)?,
            "mix_frequency_v" => self.mix_frequency_v = s.range(-64.0, 64.0)?,
            "phase" => self.phase = s.range(-TAU, TAU)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl XorGridParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "cell_divisor" => self.cell_divisor = s.range(2.0, 256.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl LogSpiralParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "tightness" => self.tightness = s.range(0.0, 32.0)?,
            "arms" => self.arms = s.range(0.0, 32.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl VortexParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "alpha" => self.alpha = s.range(0.0, 16.0)?,
            "beta" => self.beta = s.range(0.0, 16.0)?,
            "radial_frequency" => self.radial_freq = s.range(0.0, 64.0)?,
            "angular_frequency" => self.angular_freq = s.range(0.0, 32.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl KaleidoscopeParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "sectors" => self.sectors = s.range(3.0, 64.0)?.round(),
            "frequency_a" => self.freq_a = s.range(0.0, 64.0)?,
            "frequency_b" => self.freq_b = s.range(0.0, 64.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl StarburstParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "sharpness" => self.sharpness = s.range(0.1, 8.0)?,
            "density" => self.density = s.range(0.0, 64.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl DomainWarpParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "delta" => self.delta = s.range(0.0, 2.0)?,
            "omega_x" => self.omega_x = s.range(0.0, 16.0)?,
            "omega_y" => self.omega_y = s.range(0.0, 16.0)?,
            "frequency_x" => self.kx = s.range(0.0, 64.0)?,
            "frequency_y" => self.ky = s.range(0.0, 64.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl PlasmaParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "a" => self.a = s.range(0.0, 32.0)?,
            "b" => self.b = s.range(0.0, 32.0)?,
            "c" => self.c = s.range(0.0, 32.0)?,
            "d" => self.d = s.range(0.0, 32.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl LissajousParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "mx" => self.mx = s.range(0.0, 8.0)?,
            "my" => self.my = s.range(0.0, 8.0)?,
            "nx" => self.nx = s.range(0.0, 32.0)?,
            "ny" => self.ny = s.range(0.0, 32.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl DiamondParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "metric" => {
                self.metric = match s.range(0.0, 3.0)?.round() as u32 {
                    0 => DiamondMetric::Lp(1.0),
                    1 => DiamondMetric::Lp(2.0),
                    2 => DiamondMetric::Lp(6.0),
                    _ => DiamondMetric::Chebyshev,
                }
            }
            "density" => self.density = s.range(0.0, 64.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl OrbitTrapParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "fold_u" => self.fold_u = s.range(0.0, 4.0)?,
            "fold_v" => self.fold_v = s.range(0.0, 4.0)?,
            "iterations" => self.iterations = s.range(1.0, 64.0)?.round() as u32,
            "kappa" => self.kappa = s.range(0.0, 128.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl MandelbrotParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "center_u" => self.center_u = s.range(-3.0, 3.0)?,
            "center_v" => self.center_v = s.range(-3.0, 3.0)?,
            "scale" => self.scale = s.range(0.001, 8.0)?,
            "rotation" => self.rotation = s.range(-TAU, TAU)?,
            "max_iter" => self.max_iter = s.range(8.0, 4096.0)?.round() as u32,
            "alpha" => self.alpha = s.range(0.0001, 4.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl JuliaParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "c_re" => self.c_re = s.range(-2.0, 2.0)?,
            "c_im" => self.c_im = s.range(-2.0, 2.0)?,
            "scale" => self.scale = s.range(0.001, 8.0)?,
            "rotation" => self.rotation = s.range(-TAU, TAU)?,
            "max_iter" => self.max_iter = s.range(8.0, 4096.0)?.round() as u32,
            "alpha" => self.alpha = s.range(0.0001, 4.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl BurningShipParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "center_u" => self.center_u = s.range(-3.0, 3.0)?,
            "center_v" => self.center_v = s.range(-3.0, 3.0)?,
            "scale" => self.scale = s.range(0.001, 8.0)?,
            "rotation" => self.rotation = s.range(-TAU, TAU)?,
            "max_iter" => self.max_iter = s.range(8.0, 4096.0)?.round() as u32,
            "alpha" => self.alpha = s.range(0.0001, 4.0)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl MandelboxParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "sigma" => self.sigma = s.range(1.01, 8.0)?,
            "translate_u" => self.translate[0] = s.range(-4.0, 4.0)?,
            "translate_v" => self.translate[1] = s.range(-4.0, 4.0)?,
            "iterations" => self.iterations = s.range(1.0, 64.0)?.round() as u32,
            "beta" => self.beta = s.range(0.0001, 4.0)?,
            "rotation" => self.rotation = s.range(-TAU, TAU)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl ApollonianParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "a" => self.a = s.range(-2.0, 2.0)?,
            "b" => self.b = s.range(-2.0, 2.0)?,
            "r_inv" => self.r_inv = s.range(0.001, 4.0)?,
            "iterations" => self.iterations = s.range(1.0, 64.0)?.round() as u32,
            "kappa" => self.kappa = s.range(0.0, 256.0)?,
            "rotation" => self.rotation = s.range(-TAU, TAU)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl SierpinskiParams {
    fn set(&mut self, s: &ParamSetter) -> Result<bool, ParamError> {
        match s.key {
            "vertex_u" => self.vertex_u = s.range(-4.0, 4.0)?,
            "vertex_v" => self.vertex_v = s.range(-4.0, 4.0)?,
            "iterations" => self.iterations = s.range(1.0, 24.0)?.round() as u32,
            "gamma" => self.gamma = s.range(0.0, 64.0)?,
            "rotation" => self.rotation = s.range(-TAU, TAU)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// Dynamic warp transform shared by the GL shader and software renderer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Warp {
    /// Warp origin in normalized `[0, 1]` texture coordinates.
    pub center: [f32; 2],
    /// `> 1` zooms in, `< 1` zooms out.
    pub zoom: f32,
    /// Rotation in radians, clockwise in screen space.
    pub rotation: f32,
}

impl Default for Warp {
    fn default() -> Self {
        Self {
            center: [0.5, 0.5],
            zoom: 1.0,
            rotation: 0.0,
        }
    }
}

impl Warp {
    /// Precompute the rotation and inverse zoom for a frame. This keeps
    /// trigonometry out of the per-pixel path.
    pub fn sampler(&self) -> WarpSampler {
        let (sin, cos) = self.rotation.sin_cos();
        WarpSampler {
            center: self.center,
            inv_zoom: 1.0 / self.zoom.clamp(0.02, 64.0),
            sin,
            cos,
        }
    }

    /// Apply origin offset, rotation and zoom, wrapping into `[0, 1)`.
    pub fn transform(&self, uv: [f32; 2]) -> [f32; 2] {
        self.sampler().apply(uv)
    }

    /// Zoom by a multiplicative factor.
    pub fn zoom_by(&mut self, factor: f32) {
        self.zoom = (self.zoom * factor).clamp(0.1, 32.0);
    }

    /// Rotate by an angle in radians.
    pub fn rotate_by(&mut self, radians: f32) {
        self.rotation += radians;
    }
}

/// Per-frame warp constants; cheaper than calling `sin_cos` per pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpSampler {
    center: [f32; 2],
    inv_zoom: f32,
    sin: f32,
    cos: f32,
}

impl WarpSampler {
    pub fn apply(&self, uv: [f32; 2]) -> [f32; 2] {
        let dx = uv[0] - self.center[0];
        let dy = uv[1] - self.center[1];
        let rx = dx * self.cos - dy * self.sin;
        let ry = dx * self.sin + dy * self.cos;
        [
            wrap01(self.center[0] + rx * self.inv_zoom),
            wrap01(self.center[1] + ry * self.inv_zoom),
        ]
    }
}

fn wrap01(x: f32) -> f32 {
    x - x.floor()
}

fn seed_unit(seed: u64) -> f64 {
    (splitmix64(seed) >> 11) as f64 / (1u64 << 53) as f64
}

fn seeded_range(seed: u64, salt: u64, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * seed_unit(seed ^ salt)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;
    use std::collections::HashSet;
    use std::hash::{Hash, Hasher};

    fn hash_lut(lut: &SpatialLut) -> u64 {
        let mut hasher = DefaultHasher::new();
        let spec = lut.spec();
        spec.pattern.hash(&mut hasher);
        spec.size.hash(&mut hasher);
        spec.seed.hash(&mut hasher);
        lut.indices().hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn indices_stay_inside_palette_for_every_size_and_pattern() {
        for size in LutSize::ALL {
            let n = size.dimension();
            // Full 4096 LUTs are expensive in debug builds; one seed still
            // exercises the mapping at the largest size.
            let seeds: &[u64] = if size == LutSize::S4096 {
                &[1]
            } else {
                &[1, 42]
            };
            for pattern in Pattern::ALL {
                for &seed in seeds {
                    let spec = LutSpec::new(pattern, size, seed);
                    let lut = generate(&spec);
                    assert_eq!(lut.len(), n * n);
                    lut.validate(n).unwrap_or_else(|err| {
                        panic!("{pattern} at {size} (seed {seed}) produced invalid LUT: {err}")
                    });
                }
            }
        }
    }

    #[test]
    fn every_pattern_produces_varied_indices() {
        for pattern in Pattern::ALL {
            let lut = generate(&LutSpec::new(pattern, LutSize::S256, 5));
            let unique: HashSet<u16> = lut.indices().iter().copied().collect();
            assert!(
                unique.len() > 8,
                "{pattern} produced only {} distinct indices",
                unique.len()
            );
        }
    }

    #[test]
    fn deterministic_across_all_sizes() {
        for size in LutSize::ALL {
            for pattern in [Pattern::Rings, Pattern::VortexTwist, Pattern::OrbitTrap] {
                let spec = LutSpec::new(pattern, size, 7);
                let first = generate(&spec);
                let second = generate(&spec);
                assert_eq!(
                    hash_lut(&first),
                    hash_lut(&second),
                    "parallel generation must be deterministic for {pattern} at {size}"
                );
            }
        }
    }

    #[test]
    fn single_threaded_matches_parallel() {
        for size in LutSize::ALL {
            let spec = LutSpec::new(Pattern::LogSpiral, size, 99);
            let parallel = generate(&spec);
            let single = generate_single(&spec);
            assert_eq!(
                hash_lut(&parallel),
                hash_lut(&single),
                "parallel and single-thread generation differ at {size}"
            );
        }
    }

    #[test]
    fn cancelling_generation_drops_the_result() {
        let cancel = AtomicBool::new(true);
        let spec = LutSpec::new(Pattern::Tunnel, LutSize::S256, 3);
        assert!(generate_cancellable(&spec, &cancel).is_none());
    }

    #[test]
    fn seed_changes_pattern_but_stays_deterministic() {
        let a = generate(&LutSpec::new(Pattern::Rings, LutSize::S256, 1));
        let b = generate(&LutSpec::new(Pattern::Rings, LutSize::S256, 1));
        let c = generate(&LutSpec::new(Pattern::Rings, LutSize::S256, 2));
        assert_eq!(hash_lut(&a), hash_lut(&b));
        assert_ne!(hash_lut(&a), hash_lut(&c));
    }

    #[test]
    fn every_documented_parameter_key_is_recognized() {
        for pattern in Pattern::ALL {
            let keys = parameter_keys(pattern);
            assert!(
                !keys.is_empty(),
                "{pattern} must expose at least one parameter"
            );
            for key in keys {
                let mut params = PatternParams::from_seed(pattern, 0);
                match params.set(key, f64::NAN) {
                    Err(ParamError::NotFinite { .. }) => {}
                    Err(other) => panic!("{pattern}.{key} rejected as {other}"),
                    Ok(()) => panic!("{pattern}.{key} accepted a non-finite value"),
                }
            }
        }
    }

    #[test]
    fn overrides_change_the_lut_and_match_defaults_when_empty() {
        let seed = 17;
        let default = LutSpec::new(Pattern::SmoothMandelbrot, LutSize::S256, seed);
        let empty = LutSpec::with_overrides(
            Pattern::SmoothMandelbrot,
            LutSize::S256,
            seed,
            &PatternOverrides::default(),
        );
        assert_eq!(default, empty);

        let mut overrides = PatternOverrides::default();
        overrides.insert("mandelbrot.center_u=-0.745").unwrap();
        overrides.insert("mandelbrot.center_v=0.11").unwrap();
        overrides.insert("mandelbrot.scale=0.32").unwrap();
        overrides.insert("mandelbrot.max_iter=96").unwrap();
        let tuned =
            LutSpec::with_overrides(Pattern::SmoothMandelbrot, LutSize::S256, seed, &overrides);
        assert_ne!(default, tuned);
        let a = generate(&default);
        let b = generate(&tuned);
        assert_ne!(hash_lut(&a), hash_lut(&b));
        b.validate(256).unwrap();
    }

    #[test]
    fn invalid_overrides_are_rejected() {
        let mut overrides = PatternOverrides::default();
        assert!(matches!(
            overrides.insert("mandelbrot.max_iter"),
            Err(ParamError::Format(_))
        ));
        assert!(matches!(
            overrides.insert("nope.max_iter=10"),
            Err(ParamError::UnknownPattern(_))
        ));
        assert!(matches!(
            overrides.insert("mandelbrot.max_iter=abc"),
            Err(ParamError::Value(_))
        ));
        assert!(matches!(
            overrides.insert("mandelbrot.nope=1"),
            Err(ParamError::UnknownKey { .. })
        ));
        assert!(matches!(
            overrides.insert("mandelbrot.max_iter=0"),
            Err(ParamError::OutOfRange { .. })
        ));
        assert!(overrides.is_empty());
    }

    #[test]
    fn warp_transform_wraps_and_zooms() {
        let warp = Warp {
            center: [0.25, 0.75],
            zoom: 2.0,
            rotation: std::f32::consts::FRAC_PI_2,
        };
        for uv in [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.1, 0.9]] {
            let out = warp.transform(uv);
            assert!((0.0..1.0).contains(&out[0]));
            assert!((0.0..1.0).contains(&out[1]));
        }
        assert_eq!(Warp::default().transform([0.3, 0.7]), [0.3, 0.7]);
    }

    #[test]
    fn size_parsing_round_trips() {
        for size in LutSize::ALL {
            assert_eq!(size.as_str().parse::<LutSize>().unwrap(), size);
        }
        assert!("512".parse::<LutSize>().is_err());
    }

    #[test]
    fn pattern_parsing_and_cycle_cover_all_variants() {
        let mut seen = Vec::new();
        let mut current = Pattern::Rings;
        for _ in 0..Pattern::ALL.len() {
            seen.push(current);
            current = current.next();
        }
        assert_eq!(current, Pattern::Rings);
        for pattern in seen {
            assert_eq!(pattern.as_str().parse::<Pattern>().unwrap(), pattern);
        }
        // Aliases from the equation names documented in the README.
        assert_eq!(
            "vortex_twist".parse::<Pattern>().unwrap(),
            Pattern::VortexTwist
        );
        assert_eq!(
            "hyperbolic_kaleidoscope".parse::<Pattern>().unwrap(),
            Pattern::Kaleidoscope
        );
        assert_eq!(
            "domain_warp_grid".parse::<Pattern>().unwrap(),
            Pattern::DomainWarp
        );
        assert_eq!(
            "diamond_rings".parse::<Pattern>().unwrap(),
            Pattern::DiamondRings
        );
        assert_eq!(
            "orbit_trap_fold".parse::<Pattern>().unwrap(),
            Pattern::OrbitTrap
        );
        assert_eq!(
            "smooth_mandelbrot".parse::<Pattern>().unwrap(),
            Pattern::SmoothMandelbrot
        );
        assert_eq!("julia_set".parse::<Pattern>().unwrap(), Pattern::JuliaSet);
        assert_eq!(
            "burning_ship".parse::<Pattern>().unwrap(),
            Pattern::BurningShip
        );
        assert_eq!(
            "mandelbox_fold".parse::<Pattern>().unwrap(),
            Pattern::MandelboxFold
        );
        assert_eq!(
            "apollonian_inversion".parse::<Pattern>().unwrap(),
            Pattern::ApollonianInversion
        );
        assert_eq!(
            "sierpinski_fold".parse::<Pattern>().unwrap(),
            Pattern::SierpinskiFold
        );
        assert!("nope".parse::<Pattern>().is_err());
    }

    /// Angular terms must be continuous across the atan2 seam (v = 0, u < 0):
    /// the phase of the two rows straddling it may differ only by the normal
    /// pixel-to-pixel gradient.
    #[test]
    fn angular_patterns_have_no_seam() {
        let n = 1024;
        for pattern in [
            Pattern::Rings,
            Pattern::Tunnel,
            Pattern::Rosette,
            Pattern::LogSpiral,
            Pattern::VortexTwist,
            Pattern::Kaleidoscope,
        ] {
            for seed in 0..8 {
                let params = LutSpec::new(pattern, LutSize::S1024, seed).params;
                for x in (0..n / 2 - 64).step_by(8) {
                    let a = pattern_phase(params, x, n / 2 - 1, n).rem_euclid(1.0);
                    let b = pattern_phase(params, x, n / 2, n).rem_euclid(1.0);
                    let d = (a - b).abs();
                    assert!(
                        d.min(1.0 - d) < 0.08,
                        "{pattern} seed {seed} x {x}: seam jump {d}"
                    );
                }
            }
        }
    }
}
