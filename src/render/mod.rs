//! Rendering backends.
//!
//! `gl` is the interactive OpenGL ES backend; `software` is the headless
//! renderer used for `--headless`, frame dumps and benchmarks. Both consume
//! the same [`crate::engine::FrameState`] and apply the same warp transform.

pub mod image;
pub mod software;

#[cfg(any(feature = "gl", feature = "kms", feature = "web"))]
pub mod gl_core;

#[cfg(feature = "gl")]
pub mod gl;

#[cfg(feature = "kms")]
pub mod kms;

pub use image::{default_screenshot_path, save_ppm_rgba};
pub use software::SoftwareRenderer;
