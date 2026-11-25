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
}

impl Pattern {
    pub const ALL: [Pattern; 7] = [
        Pattern::Rings,
        Pattern::Tunnel,
        Pattern::Rosette,
        Pattern::Moire,
        Pattern::Waves,
        Pattern::XorGrid,
        Pattern::LogSpiral,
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
            "moire" | "interference" => Ok(Pattern::Moire),
            "waves" | "wave" => Ok(Pattern::Waves),
            "xorgrid" | "xor" | "grid" => Ok(Pattern::XorGrid),
            "logspiral" | "spiral" | "log" => Ok(Pattern::LogSpiral),
            other => Err(PatternError(other.to_owned())),
        }
    }
}

#[derive(Debug, Error)]
#[error(
    "unknown pattern {0:?}; expected one of rings, tunnel, rosette, moire, waves, xorgrid, logspiral"
)]
pub struct PatternError(pub String);

/// Description of one LUT generation request. Cheap to clone and send to
/// worker threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LutSpec {
    pub pattern: Pattern,
    pub size: LutSize,
    pub seed: u64,
}

impl LutSpec {
    pub const fn new(pattern: Pattern, size: LutSize, seed: u64) -> Self {
        Self {
            pattern,
            size,
            seed,
        }
    }
}

/// Immutable `size x size` table of palette indices.
#[derive(Clone, Debug)]
pub struct SpatialLut {
    spec: LutSpec,
    indices: Vec<u16>,
}

impl SpatialLut {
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
        let phase = pattern_phase(spec.pattern, x, y, n, spec.seed);
        // phase is finite for all generators; rem_euclid also protects against
        // floating point drift at the wrap boundary.
        let scaled = phase.rem_euclid(1.0) * n as f64;
        let idx = (scaled as usize).min(n - 1);
        *slot = idx as u16;
    }
}

/// Deterministic phase field in (effectively) `[0, 1)`.
fn pattern_phase(pattern: Pattern, x: usize, y: usize, n: usize, seed: u64) -> f64 {
    let inv = 1.0 / n as f64;
    let fx = (x as f64 + 0.5) * inv;
    let fy = (y as f64 + 0.5) * inv;
    let u = fx * 2.0 - 1.0;
    let v = fy * 2.0 - 1.0;
    let r = (u * u + v * v).sqrt();
    let theta = v.atan2(u);

    let r1 = seed_unit(seed ^ 0xA5A5_5A5A_1234_5678);
    let r2 = seed_unit(seed ^ 0x1357_9BDF_2468_ACE0);
    let r3 = seed_unit(seed ^ 0xFEED_FACE_CAFE_BEEF);

    match pattern {
        Pattern::Rings => {
            let freq = 5.0 + 7.0 * r2;
            let wobble = 1.0 + 0.08 * (theta * 3.0 + r1 * TAU).sin();
            r * wobble * freq + 0.15 * theta / TAU + r1
        }
        Pattern::Tunnel => {
            let depth = 0.12 + 0.10 * r1;
            1.4 * theta / TAU + depth / (r + 0.02) + 0.6 * (r * 6.0 - theta).sin() + r2
        }
        Pattern::Rosette => {
            let arms = 5.0 + (r1 * 5.0).floor();
            let lobes = 2.0 + (r2 * 4.0).floor();
            arms * theta / TAU
                + r * (2.0 + 2.0 * r3)
                + 0.35 * (lobes * r * TAU * 0.5 + r3 * TAU).sin()
        }
        Pattern::Moire => {
            let a1 = r1 * TAU;
            let a2 = r2 * TAU;
            let c1 = (a1.cos() * 0.7, a1.sin() * 0.7);
            let c2 = (a2.cos() * 0.7, a2.sin() * 0.7);
            let d1 = ((u - c1.0).powi(2) + (v - c1.1).powi(2)).sqrt();
            let d2 = ((u - c2.0).powi(2) + (v - c2.1).powi(2)).sqrt();
            let f = 18.0 + 10.0 * r3;
            0.5 + 0.24 * (d1 * f + r1 * TAU).cos() + 0.24 * (d2 * f * 1.07 + r2 * TAU).cos()
        }
        Pattern::Waves => {
            let angle = r1 * TAU;
            let a = u * (6.0 + 4.0 * r2) * angle.cos() + v * (5.0 + 3.0 * r3) * angle.sin();
            let b = 1.6 * (u * (3.0 + 2.0 * r1) - v * (2.0 + 2.0 * r2) + r3 * TAU).sin();
            a + b
        }
        Pattern::XorGrid => {
            // Blocky XOR mosaic: cell coordinates are hashed, which gives the
            // classic hard-edged warp look without per-pixel trigonometry.
            let cell = (n / 48).max(1) as u32;
            let gx = (x as u32) / cell;
            let gy = (y as u32) / cell;
            let h = splitmix64(((gx as u64) << 32) ^ gy as u64 ^ seed);
            (h >> 11) as f64 / (1u64 << 53) as f64
        }
        Pattern::LogSpiral => {
            let arms = 2.0 + (r1 * 4.0).floor();
            let twist = 2.0 + 4.0 * r2;
            arms * theta / TAU + twist * (r + 0.05).ln() + r3
        }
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
#[derive(Clone, Copy, Debug)]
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
    use std::hash::{Hash, Hasher};

    fn hash_lut(lut: &SpatialLut) -> u64 {
        let mut hasher = DefaultHasher::new();
        lut.spec().hash(&mut hasher);
        lut.indices().hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn indices_stay_inside_palette_for_every_size_and_pattern() {
        for size in LutSize::ALL {
            let n = size.dimension();
            for pattern in Pattern::ALL {
                for seed in [1, 42, 0xDEAD_BEEF] {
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
    fn deterministic_across_all_sizes() {
        for size in LutSize::ALL {
            for pattern in [Pattern::Rings, Pattern::Waves, Pattern::XorGrid] {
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
        assert!("nope".parse::<Pattern>().is_err());
    }
}
