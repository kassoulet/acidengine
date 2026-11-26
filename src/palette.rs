//! 1D color palettes, smooth gradient synthesis and cycling state.
//!
//! Palettes are always cyclic: the first and last stops match, and lookups
//! wrap. Smooth interpolation between palette entries hides the discrete
//! steps when the cycle offset is fractional.

use std::f32::consts::TAU;
use std::fmt;
use std::str::FromStr;

use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PaletteKind {
    Classic,
    Sunset,
    Ice,
    Neon,
    Mono,
    Harmonic,
}

impl PaletteKind {
    pub const ALL: [PaletteKind; 6] = [
        PaletteKind::Classic,
        PaletteKind::Sunset,
        PaletteKind::Ice,
        PaletteKind::Neon,
        PaletteKind::Mono,
        PaletteKind::Harmonic,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            PaletteKind::Classic => "classic",
            PaletteKind::Sunset => "sunset",
            PaletteKind::Ice => "ice",
            PaletteKind::Neon => "neon",
            PaletteKind::Mono => "mono",
            PaletteKind::Harmonic => "harmonic",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|p| *p == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }
}

impl fmt::Display for PaletteKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PaletteKind {
    type Err = PaletteError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "classic" | "rainbow" => Ok(PaletteKind::Classic),
            "sunset" | "ember" => Ok(PaletteKind::Sunset),
            "ice" | "ocean" => Ok(PaletteKind::Ice),
            "neon" => Ok(PaletteKind::Neon),
            "mono" | "gray" | "grey" => Ok(PaletteKind::Mono),
            "harmonic" | "aurora" => Ok(PaletteKind::Harmonic),
            other => Err(PaletteError(other.to_owned())),
        }
    }
}

#[derive(Debug, Error)]
#[error("unknown palette {0:?}; expected one of classic, sunset, ice, neon, mono, harmonic")]
pub struct PaletteError(pub String);

/// RGBA palette with enough entries to address every LUT index.
#[derive(Clone, Debug)]
pub struct Palette {
    kind: PaletteKind,
    entries: Vec<[u8; 4]>,
}

impl Palette {
    /// Synthesize a palette of exactly `len` entries.
    pub fn generate(kind: PaletteKind, len: usize) -> Self {
        let len = len.max(1);
        let entries = match kind {
            PaletteKind::Harmonic => harmonic_entries(len),
            _ => {
                let stops = stops(kind);
                gradient_entries(len, stops)
            }
        };
        Self { kind, entries }
    }

    pub fn kind(&self) -> PaletteKind {
        self.kind
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[[u8; 4]] {
        &self.entries
    }

    /// Flat RGBA bytes for a palette texture upload.
    pub fn rgba_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.entries.len() * 4);
        for entry in &self.entries {
            bytes.extend_from_slice(entry);
        }
        bytes
    }

    /// Sample a palette entry at a fractional cycle offset.
    ///
    /// `index` is the (already cross-faded) LUT value and `cycle` is a moving
    /// offset in palette entries. The result is linearly interpolated so
    /// cycling is smooth even when the offset lands between entries.
    pub fn sample(&self, index: usize, cycle: f64) -> [u8; 4] {
        let len = self.entries.len();
        let pos = (index as f64 + cycle).rem_euclid(len as f64);
        let base = pos.floor() as usize % len;
        let next = (base + 1) % len;
        let frac = pos - pos.floor();
        mix_rgba(self.entries[base], self.entries[next], frac as f32)
    }
}

pub(crate) fn mix_rgba(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    let lerp = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    [
        lerp(a[0], b[0]),
        lerp(a[1], b[1]),
        lerp(a[2], b[2]),
        lerp(a[3], b[3]),
    ]
}

/// Multi-stop cyclic gradients. First and last stop coincide so the cycle
/// has no seam.
fn stops(kind: PaletteKind) -> &'static [(f32, [f32; 3])] {
    match kind {
        PaletteKind::Classic => &[
            (0.000, [1.00, 0.02, 0.05]),
            (0.166, [1.00, 0.92, 0.05]),
            (0.333, [0.10, 1.00, 0.15]),
            (0.500, [0.05, 0.95, 1.00]),
            (0.666, [0.10, 0.20, 1.00]),
            (0.833, [0.95, 0.08, 1.00]),
            (1.000, [1.00, 0.02, 0.05]),
        ],
        PaletteKind::Sunset => &[
            (0.000, [0.04, 0.00, 0.12]),
            (0.180, [0.38, 0.02, 0.34]),
            (0.380, [0.90, 0.08, 0.30]),
            (0.560, [1.00, 0.42, 0.05]),
            (0.720, [1.00, 0.86, 0.28]),
            (0.880, [0.42, 0.16, 0.52]),
            (1.000, [0.04, 0.00, 0.12]),
        ],
        PaletteKind::Ice => &[
            (0.000, [0.01, 0.03, 0.14]),
            (0.200, [0.03, 0.22, 0.48]),
            (0.420, [0.16, 0.62, 0.88]),
            (0.620, [0.72, 0.95, 1.00]),
            (0.780, [0.30, 0.68, 0.95]),
            (0.900, [0.05, 0.24, 0.62]),
            (1.000, [0.01, 0.03, 0.14]),
        ],
        PaletteKind::Neon => &[
            (0.000, [0.00, 0.00, 0.00]),
            (0.140, [0.10, 1.00, 0.35]),
            (0.280, [0.00, 0.04, 0.02]),
            (0.430, [0.15, 0.85, 1.00]),
            (0.570, [0.00, 0.02, 0.05]),
            (0.730, [1.00, 0.12, 0.62]),
            (0.860, [0.02, 0.00, 0.03]),
            (1.000, [0.00, 0.00, 0.00]),
        ],
        PaletteKind::Mono => &[
            (0.000, [0.00, 0.00, 0.00]),
            (0.500, [1.00, 1.00, 1.00]),
            (1.000, [0.00, 0.00, 0.00]),
        ],
        PaletteKind::Harmonic => &[],
    }
}

fn gradient_entries(len: usize, stops: &[(f32, [f32; 3])]) -> Vec<[u8; 4]> {
    debug_assert!(stops.len() >= 2);
    let mut entries = Vec::with_capacity(len);
    for i in 0..len {
        let t = i as f32 / len as f32;
        let mut segment = 0;
        while segment + 2 < stops.len() && t > stops[segment + 1].0 {
            segment += 1;
        }
        let (t0, c0) = stops[segment];
        let (t1, c1) = stops[segment + 1];
        let span = (t1 - t0).max(f32::EPSILON);
        let local = ((t - t0) / span).clamp(0.0, 1.0);
        // Smoothstep between stops avoids visible kinks at stop boundaries.
        let eased = local * local * (3.0 - 2.0 * local);
        let color = [
            c0[0] + (c1[0] - c0[0]) * eased,
            c0[1] + (c1[1] - c0[1]) * eased,
            c0[2] + (c1[2] - c0[2]) * eased,
        ];
        entries.push([
            (color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ]);
    }
    entries
}

/// Cyclic harmonic color curve: three phase-shifted cosines give smooth,
/// seamless rainbow-like tones without stop boundaries.
fn harmonic_entries(len: usize) -> Vec<[u8; 4]> {
    let phases = [0.0, 0.33, 0.67];
    (0..len)
        .map(|i| {
            let t = i as f32 / len as f32;
            [
                ((0.5 + 0.45 * (TAU * (t + phases[0])).cos()).clamp(0.0, 1.0) * 255.0).round()
                    as u8,
                ((0.5 + 0.45 * (TAU * (t + phases[1])).cos()).clamp(0.0, 1.0) * 255.0).round()
                    as u8,
                ((0.5 + 0.45 * (TAU * (t + phases[2])).cos()).clamp(0.0, 1.0) * 255.0).round()
                    as u8,
                255,
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palettes_have_exact_requested_length() {
        for len in [1, 256, 1024, 4096] {
            for kind in PaletteKind::ALL {
                let palette = Palette::generate(kind, len);
                assert_eq!(palette.len(), len, "{kind} at len {len}");
                assert!(palette.entries().iter().all(|c| c[3] == 255));
            }
        }
    }

    #[test]
    fn cycling_wraps_exactly() {
        let palette = Palette::generate(PaletteKind::Classic, 1024);
        for index in [0, 1, 511, 1023] {
            assert_eq!(
                palette.sample(index, 0.0),
                palette.sample(index, 1024.0),
                "one full palette cycle must be a no-op"
            );
            assert_eq!(palette.sample(index, 0.0), palette.sample(index, -1024.0));
        }
    }

    #[test]
    fn gradients_avoid_hard_banding() {
        for kind in PaletteKind::ALL {
            for len in [256, 1024] {
                let palette = Palette::generate(kind, len);
                let max_step = palette
                    .entries()
                    .iter()
                    .zip(palette.entries().iter().cycle().skip(1))
                    .take(len)
                    .flat_map(|(a, b)| (0..3).map(move |c| a[c].abs_diff(b[c])))
                    .max()
                    .unwrap();
                assert!(
                    max_step <= 24,
                    "{kind} at len {len} has a {max_step}-level jump"
                );
            }
        }
    }

    #[test]
    fn sample_indices_are_in_bounds_with_fractional_cycles() {
        let palette = Palette::generate(PaletteKind::Harmonic, 256);
        for index in [0, 128, 255] {
            for cycle in [-7.5, 0.0, 0.25, 255.75, 1000.5] {
                let _ = palette.sample(index, cycle);
            }
        }
        assert_eq!(palette.rgba_bytes().len(), palette.len() * 4);
    }

    #[test]
    fn palette_parsing_and_cycling_cover_all_variants() {
        let mut kind = PaletteKind::Classic;
        let mut seen = Vec::new();
        for _ in 0..PaletteKind::ALL.len() {
            seen.push(kind);
            kind = kind.next();
        }
        assert_eq!(kind, PaletteKind::Classic);
        for kind in seen {
            assert_eq!(kind.as_str().parse::<PaletteKind>().unwrap(), kind);
        }
        assert!("not-a-palette".parse::<PaletteKind>().is_err());
    }
}
