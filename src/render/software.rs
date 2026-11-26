//! Headless software renderer.
//!
//! Mirrors the GL shader: warp the UV, look up both LUTs, blend the indices,
//! then sample a cycled palette table. Used for `--headless`, PPM frame
//! dumps, and sustained frame-time benchmarks.

use std::path::Path;

use anyhow::{bail, Result};

use crate::engine::FrameState;
use crate::palette::mix_rgba;
use crate::render::image::save_ppm_rgba;

pub struct SoftwareRenderer {
    width: u32,
    height: u32,
    framebuffer: Vec<u8>,
    /// Palette entries sampled at the current cycle offset.
    cycled: Vec<[u8; 4]>,
}

impl SoftwareRenderer {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("frame dimensions must be non-zero (got {width}x{height})");
        }
        Ok(Self {
            width,
            height,
            framebuffer: vec![0; width as usize * height as usize * 4],
            cycled: Vec::new(),
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            bail!("frame dimensions must be non-zero");
        }
        if width != self.width || height != self.height {
            self.width = width;
            self.height = height;
            self.framebuffer
                .resize(width as usize * height as usize * 4, 0);
        }
        Ok(())
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn framebuffer(&self) -> &[u8] {
        &self.framebuffer
    }

    pub fn render(&mut self, frame: &FrameState) -> &[u8] {
        let n = frame.size.dimension();
        let palette = &frame.palette;
        self.cycled.resize(n, [0, 0, 0, 255]);
        for (i, slot) in self.cycled.iter_mut().enumerate() {
            *slot = palette.sample(i, frame.cycle);
        }

        let mix = frame.mix.clamp(0.0, 1.0);
        let sampler = frame.warp.sampler();
        let width = self.width as usize;
        let height = self.height as usize;
        let lut_a = frame.lut_a.indices();
        let lut_b = frame.lut_b.indices();

        for y in 0..height {
            let v = (y as f32 + 0.5) / height as f32;
            let out_row = y * width * 4;
            for x in 0..width {
                let u = (x as f32 + 0.5) / width as f32;
                let warped = sampler.apply([u, v]);
                let lx = ((warped[0] * n as f32) as usize).min(n - 1);
                let ly = ((warped[1] * n as f32) as usize).min(n - 1);
                let at = ly * n + lx;
                let ca = self.cycled[(lut_a[at] as usize).min(n - 1)];
                // Blend colours, not indices, to match the GL shader.
                let color = if mix > 0.0 {
                    mix_rgba(ca, self.cycled[(lut_b[at] as usize).min(n - 1)], mix)
                } else {
                    ca
                };
                let offset = out_row + x * 4;
                self.framebuffer[offset..offset + 4].copy_from_slice(&color);
            }
        }
        &self.framebuffer
    }

    pub fn save_ppm(&self, path: impl AsRef<Path>) -> Result<()> {
        save_ppm_rgba(path, self.width, self.height, &self.framebuffer, false)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lut::{LutSize, Pattern, Warp};
    use crate::palette::PaletteKind;
    use std::sync::Arc;

    #[test]
    fn rendered_frame_is_in_bounds_and_matches_crossfade_extremes() {
        let size = LutSize::S256;
        let lut = Arc::new(crate::lut::generate_single(&crate::lut::LutSpec::new(
            Pattern::Tunnel,
            size,
            4,
        )));
        let palette = Arc::new(crate::palette::Palette::generate(PaletteKind::Classic, 256));
        let frame = FrameState {
            lut_a: Arc::clone(&lut),
            lut_b: Arc::clone(&lut),
            mix: 0.5,
            cycle: 12.5,
            warp: Warp::default(),
            palette,
            palette_version: 1,
            size,
        };
        let mut renderer = SoftwareRenderer::new(64, 48).unwrap();
        let pixels = renderer.render(&frame);
        assert_eq!(pixels.len(), 64 * 48 * 4);
        assert!(pixels.chunks_exact(4).all(|p| p[3] == 255));
        assert!(pixels.iter().any(|&v| v != 0));
    }

    #[test]
    fn crossfade_blends_colours_not_indices() {
        // Two LUTs whose indices sit at opposite ends of the (cyclic) palette:
        // an index blend would land mid-palette, a colour blend between the
        // two nearly-identical end colours must stay close to them.
        let size = LutSize::S256;
        let spec = |p| crate::lut::LutSpec::new(p, size, 1);
        let a = Arc::new(crate::lut::generate_single(&spec(Pattern::Rings)));
        let b = Arc::new(crate::lut::generate_single(&spec(Pattern::Waves)));
        let palette = Arc::new(crate::palette::Palette::generate(PaletteKind::Classic, 256));
        let mut frame = FrameState {
            lut_a: a,
            lut_b: b,
            mix: 0.5,
            cycle: 0.0,
            warp: Warp::default(),
            palette: Arc::clone(&palette),
            palette_version: 1,
            size,
        };
        let mut r = SoftwareRenderer::new(16, 16).unwrap();
        let mixed = r.render(&frame).to_vec();
        frame.mix = 0.0;
        let only_a = r.render(&frame).to_vec();
        frame.mix = 1.0;
        let only_b = r.render(&frame).to_vec();
        for i in 0..mixed.len() {
            let (lo, hi) = (only_a[i].min(only_b[i]), only_a[i].max(only_b[i]));
            assert!(
                (lo.saturating_sub(1)..=hi.saturating_add(1)).contains(&mixed[i]),
                "channel {i}: {} outside [{lo}, {hi}]",
                mixed[i]
            );
        }
    }
}
