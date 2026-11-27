//! Deterministic effects gallery.
//!
//! `acidengine --gallery <DIR>` renders every built-in pattern once through
//! the software renderer, composes a contact sheet, and writes a small
//! self-contained HTML/Markdown gallery. The render is a pure function of the
//! LUT size, seed and `--param` overrides, so the committed gallery can be
//! refreshed by a pre-commit hook without ever producing spurious changes.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};

use crate::engine::FrameState;
use crate::lut::{generate_single, LutSize, LutSpec, Pattern, PatternOverrides, Warp};
use crate::palette::{Palette, PaletteKind};
use crate::render::image::save_png_rgba;
use crate::render::SoftwareRenderer;

/// Size of one effect thumbnail in the contact sheet and Markdown gallery.
pub const CELL_WIDTH: u32 = 192;
pub const CELL_HEIGHT: u32 = 108;

const SHEET_COLUMNS: usize = 4;
/// Contact-sheet cells are smaller than the individual PNGs to keep the
/// committed sheet comfortably under the pre-commit large-file limit.
const SHEET_CELL_WIDTH: u32 = 128;
const SHEET_CELL_HEIGHT: u32 = 72;
const SHEET_GAP: u32 = 8;
const SHEET_PADDING: u32 = 12;
const SHEET_BACKGROUND: [u8; 4] = [10, 10, 14, 255];
const PALETTE_STRIP_WIDTH: u32 = 256;
const PALETTE_STRIP_HEIGHT: u32 = 28;

/// Everything needed to reproduce a gallery image byte-for-byte.
#[derive(Clone, Debug)]
pub struct GalleryConfig {
    pub dir: PathBuf,
    /// LUT/palette resolution. 256 keeps the gallery quick to regenerate.
    pub size: LutSize,
    pub seed: u64,
    pub overrides: PatternOverrides,
    pub cell_width: u32,
    pub cell_height: u32,
}

impl Default for GalleryConfig {
    fn default() -> Self {
        Self {
            dir: PathBuf::from("docs/gallery"),
            size: LutSize::S256,
            seed: 1,
            overrides: PatternOverrides::default(),
            cell_width: CELL_WIDTH,
            cell_height: CELL_HEIGHT,
        }
    }
}

/// What a gallery run produced, for the CLI summary line.
#[derive(Clone, Debug)]
pub struct GallerySummary {
    pub dir: PathBuf,
    pub effects: usize,
    pub palettes: usize,
    pub contact_sheet: PathBuf,
}

struct Thumbnail {
    pattern: Pattern,
    palette: PaletteKind,
    pixels: Vec<u8>,
}

/// Render every effect and palette, then write the PNGs and gallery pages.
pub fn render(config: &GalleryConfig) -> Result<GallerySummary> {
    if config.cell_width == 0 || config.cell_height == 0 {
        anyhow::bail!("gallery cell dimensions must be non-zero");
    }
    fs::create_dir_all(&config.dir)
        .with_context(|| format!("creating gallery directory {}", config.dir.display()))?;

    let mut renderer = SoftwareRenderer::new(config.cell_width, config.cell_height)?;
    let mut thumbs = Vec::with_capacity(Pattern::ALL.len());

    for (index, &pattern) in Pattern::ALL.iter().enumerate() {
        let palette_kind = PaletteKind::ALL[index % PaletteKind::ALL.len()];
        let spec = LutSpec::with_overrides(pattern, config.size, config.seed, &config.overrides);
        let lut = Arc::new(generate_single(&spec));
        let palette = Arc::new(Palette::generate(palette_kind, config.size.dimension()));
        // Offset the cycle per effect so the sheet shows a spread of colours
        // rather than every pattern starting on palette entry zero.
        let cycle = (0.27 + index as f64 * 0.031).fract() * palette.len() as f64;
        let frame = FrameState {
            lut_a: Arc::clone(&lut),
            lut_b: lut,
            mix: 0.0,
            cycle,
            warp: Warp::default(),
            palette,
            palette_version: 1,
            size: config.size,
        };
        let pixels = renderer.render(&frame).to_vec();
        let path = config.dir.join(format!("{}.png", pattern.as_str()));
        save_png_rgba(&path, config.cell_width, config.cell_height, &pixels, false)
            .with_context(|| format!("writing {}", path.display()))?;
        thumbs.push(Thumbnail {
            pattern,
            palette: palette_kind,
            pixels,
        });
    }

    for &palette_kind in PaletteKind::ALL.iter() {
        write_palette_strip(&config.dir, palette_kind)?;
    }

    let contact_sheet = config.dir.join("contact-sheet.png");
    write_contact_sheet(config, &thumbs, &contact_sheet)?;
    write_markdown(config, &thumbs, &config.dir.join("README.md"))?;
    write_html(config, &thumbs, &config.dir.join("index.html"))?;

    Ok(GallerySummary {
        dir: config.dir.clone(),
        effects: thumbs.len(),
        palettes: PaletteKind::ALL.len(),
        contact_sheet,
    })
}

fn write_palette_strip(dir: &Path, kind: PaletteKind) -> Result<()> {
    let palette = Palette::generate(kind, PALETTE_STRIP_WIDTH as usize);
    let entries = palette.entries();
    let mut rgba = Vec::with_capacity((PALETTE_STRIP_WIDTH * PALETTE_STRIP_HEIGHT * 4) as usize);
    for _ in 0..PALETTE_STRIP_HEIGHT {
        for color in entries {
            rgba.extend_from_slice(color);
        }
    }
    let path = dir.join(format!("palette-{}.png", kind.as_str()));
    save_png_rgba(
        &path,
        PALETTE_STRIP_WIDTH,
        PALETTE_STRIP_HEIGHT,
        &rgba,
        false,
    )
    .with_context(|| format!("writing {}", path.display()))
}

fn write_contact_sheet(config: &GalleryConfig, thumbs: &[Thumbnail], path: &Path) -> Result<()> {
    let cell_width = config.cell_width.clamp(1, SHEET_CELL_WIDTH);
    let cell_height = config.cell_height.clamp(1, SHEET_CELL_HEIGHT);
    let rows = thumbs.len().div_ceil(SHEET_COLUMNS);
    let width = SHEET_PADDING * 2
        + SHEET_COLUMNS as u32 * cell_width
        + SHEET_COLUMNS.saturating_sub(1) as u32 * SHEET_GAP;
    let height =
        SHEET_PADDING * 2 + rows as u32 * cell_height + rows.saturating_sub(1) as u32 * SHEET_GAP;
    let mut sheet = vec![0u8; width as usize * height as usize * 4];
    for pixel in sheet.chunks_exact_mut(4) {
        pixel.copy_from_slice(&SHEET_BACKGROUND);
    }

    for (index, thumb) in thumbs.iter().enumerate() {
        let x = SHEET_PADDING + (index % SHEET_COLUMNS) as u32 * (cell_width + SHEET_GAP);
        let y = SHEET_PADDING + (index / SHEET_COLUMNS) as u32 * (cell_height + SHEET_GAP);
        blit_scaled(
            &mut sheet,
            width,
            &thumb.pixels,
            config.cell_width,
            config.cell_height,
            cell_width,
            cell_height,
            x,
            y,
        );
    }

    save_png_rgba(path, width, height, &sheet, false)
        .with_context(|| format!("writing {}", path.display()))
}

/// Nearest-neighbour downscale of one thumbnail into the contact sheet.
#[allow(clippy::too_many_arguments)]
fn blit_scaled(
    dst: &mut [u8],
    dst_width: u32,
    src: &[u8],
    src_width: u32,
    src_height: u32,
    cell_width: u32,
    cell_height: u32,
    x0: u32,
    y0: u32,
) {
    let dst_row = dst_width as usize * 4;
    for y in 0..cell_height {
        let sy = (y as u64 * src_height as u64 / cell_height as u64) as usize;
        let row_start = (y0 as usize + y as usize) * dst_row + x0 as usize * 4;
        for x in 0..cell_width {
            let sx = (x as u64 * src_width as u64 / cell_width as u64) as usize;
            let src_start = (sy * src_width as usize + sx) * 4;
            let offset = row_start + x as usize * 4;
            dst[offset..offset + 4].copy_from_slice(&src[src_start..src_start + 4]);
        }
    }
}

fn write_markdown(config: &GalleryConfig, thumbs: &[Thumbnail], path: &Path) -> Result<()> {
    let mut md = String::new();
    writeln!(md, "# Effects gallery")?;
    writeln!(md)?;
    writeln!(
        md,
        "Every built-in pattern rendered by the software renderer from a {} LUT and seed {}.",
        config.size, config.seed
    )?;
    writeln!(md)?;
    writeln!(
        md,
        "_Generated by `acidengine --gallery docs/gallery`; the `effects-gallery` \
         pre-commit hook refreshes this directory when a generator, palette or the \
         software renderer changes. Do not edit by hand._"
    )?;
    writeln!(md)?;
    writeln!(
        md,
        "[![Contact sheet](contact-sheet.png)](contact-sheet.png)"
    )?;
    writeln!(md)?;
    writeln!(md, "## Effects")?;
    writeln!(md)?;

    for chunk in thumbs.chunks(3) {
        writeln!(md, "| | | |")?;
        writeln!(md, "| --- | --- | --- |")?;
        write!(md, "|")?;
        for thumb in chunk {
            let name = thumb.pattern.as_str();
            write!(
                md,
                " [![{name}]({name}.png)]({name}.png)<br>**{name}** · {} |",
                thumb.palette
            )?;
        }
        for _ in chunk.len()..3 {
            write!(md, " |")?;
        }
        writeln!(md)?;
        writeln!(md)?;
    }

    writeln!(md, "## Palettes")?;
    writeln!(md)?;
    for chunk in PaletteKind::ALL.chunks(3) {
        writeln!(md, "| | | |")?;
        writeln!(md, "| --- | --- | --- |")?;
        write!(md, "|")?;
        for kind in chunk {
            let name = kind.as_str();
            write!(
                md,
                " [![{name}](palette-{name}.png)](palette-{name}.png)<br>**{name}** |"
            )?;
        }
        for _ in chunk.len()..3 {
            write!(md, " |")?;
        }
        writeln!(md)?;
        writeln!(md)?;
    }

    // End-of-file-fixer wants exactly one trailing newline; the table loop
    // leaves one blank line behind, so trim before writing.
    fs::write(path, format!("{}\n", md.trim_end()))
        .with_context(|| format!("writing {}", path.display()))
}

fn write_html(config: &GalleryConfig, thumbs: &[Thumbnail], path: &Path) -> Result<()> {
    let mut html = String::new();
    html.push_str(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>acidengine effects gallery</title>\n<style>\n\
         :root { color-scheme: dark; --bg:#0a0a0e; --panel:#15151d; --text:#e8e8f0; \
         --muted:#8d8da0; --accent:#7df9ff; }\n\
         * { box-sizing: border-box; }\n\
         body { margin:0; padding:2rem; background:var(--bg); color:var(--text); \
         font:15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; }\n\
         h1,h2 { font-weight:600; letter-spacing:-.02em; }\n\
         h1 { margin:0 0 .25rem; font-size:1.8rem; }\n\
         p { color:var(--muted); max-width:70ch; }\n\
         code { color:var(--accent); }\n\
         .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr)); \
         gap:1rem; margin:1.5rem 0 2.5rem; }\n\
         figure { margin:0; background:var(--panel); border:1px solid #252532; \
         border-radius:10px; overflow:hidden; }\n\
         figure img { display:block; width:100%; height:auto; aspect-ratio:16/9; }\n\
         figcaption { display:flex; justify-content:space-between; gap:.5rem; \
         padding:.55rem .7rem; font-size:.9rem; }\n\
         figcaption span { color:var(--muted); }\n\
         .palettes { display:grid; grid-template-columns:repeat(auto-fill,minmax(240px,1fr)); \
         gap:1rem; }\n\
         .palettes figure img { aspect-ratio:auto; }\n\
         a { color:inherit; }\n</style>\n</head>\n<body>\n",
    );
    writeln!(html, "<h1>acidengine effects gallery</h1>")?;
    writeln!(
        html,
        "<p>{} patterns rendered by the software renderer at LUT {} from seed {}. \
         Refresh with <code>acidengine --gallery docs/gallery</code>.</p>",
        thumbs.len(),
        config.size,
        config.seed
    )?;
    writeln!(html, "<section class=\"grid\">")?;
    for thumb in thumbs {
        let name = thumb.pattern.as_str();
        writeln!(
            html,
            "<figure><a href=\"{name}.png\"><img src=\"{name}.png\" alt=\"{name} pattern\" \
             width=\"{}\" height=\"{}\" loading=\"lazy\"></a>\
             <figcaption><strong>{name}</strong><span>{}</span></figcaption></figure>",
            config.cell_width, config.cell_height, thumb.palette
        )?;
    }
    writeln!(html, "</section>")?;
    writeln!(html, "<h2>Palettes</h2>")?;
    writeln!(html, "<section class=\"palettes\">")?;
    for kind in PaletteKind::ALL {
        let name = kind.as_str();
        writeln!(
            html,
            "<figure><a href=\"palette-{name}.png\"><img src=\"palette-{name}.png\" \
             alt=\"{name} palette\" width=\"{PALETTE_STRIP_WIDTH}\" \
             height=\"{PALETTE_STRIP_HEIGHT}\" loading=\"lazy\"></a>\
             <figcaption><strong>{name}</strong></figcaption></figure>"
        )?;
    }
    writeln!(html, "</section>")?;
    writeln!(html, "</body>\n</html>")?;

    fs::write(path, html).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!(
            "acidengine-gallery-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn writes_a_complete_gallery() {
        let dir = temp_dir();
        let config = GalleryConfig {
            dir: dir.clone(),
            cell_width: 32,
            cell_height: 18,
            ..GalleryConfig::default()
        };
        let summary = render(&config).unwrap();
        assert_eq!(summary.effects, Pattern::ALL.len());
        assert_eq!(summary.palettes, PaletteKind::ALL.len());
        assert!(summary.contact_sheet.is_file());
        assert!(dir.join("index.html").is_file());
        assert!(dir.join("README.md").is_file());
        for pattern in Pattern::ALL {
            assert!(dir.join(format!("{}.png", pattern.as_str())).is_file());
        }
        let html = fs::read_to_string(dir.join("index.html")).unwrap();
        assert!(html.contains("acidengine effects gallery"));
        assert!(html.contains("sierpinski"));
        let png = fs::read(dir.join("rings.png")).unwrap();
        assert!(png.starts_with(&[0x89, b'P', b'N', b'G']));
        let _ = fs::remove_dir_all(dir);
    }
}
