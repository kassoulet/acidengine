//! `acidengine`: procedural AcidWarp-style visual synthesis.
//!
//! The animation path is deliberately cheap:
//!
//! 1. A spatial LUT stores one `u16` phase index per output pixel.
//! 2. A 1D palette maps indices to RGBA.
//! 3. Each frame only moves a palette cycle offset; the LUT is never
//!    re-evaluated per frame.
//! 4. New LUTs are generated on a Rayon worker pool and blended with the
//!    current one by the renderer's cross-fade shader.

pub mod audio;
pub mod bench;
pub mod cli;
pub mod engine;
pub mod gallery;
#[cfg(feature = "kms")]
pub mod kms_app;
pub mod lut;
pub mod palette;
pub mod render;
#[cfg(all(feature = "web", target_arch = "wasm32"))]
pub mod web;
pub mod worker;

pub use engine::{Command, Engine, EngineConfig, FrameState};
pub use lut::{LutSize, Pattern, SpatialLut, Warp};
pub use palette::{Palette, PaletteKind};
