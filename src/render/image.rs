//! Minimal image output.
//!
//! PPM is used for frame dumps so they need no image codec at all; it opens in
//! GIMP, ImageMagick, ffmpeg, and most Pi viewers. The generated effects
//! gallery uses PNG (through the small, pure-Rust `png` crate) because browsers
//! and GitHub can display it directly.

use std::fs::File;
use std::io::{BufWriter, Error, ErrorKind, Result, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Save an RGBA byte buffer as binary PPM (RGB), optionally flipping rows
/// (OpenGL readback is bottom-up).
pub fn save_ppm_rgba(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    rgba: &[u8],
    flip_y: bool,
) -> Result<()> {
    let expected = width as usize * height as usize * 4;
    if rgba.len() < expected {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("expected {expected} RGBA bytes, got {}", rgba.len()),
        ));
    }
    let file = File::create(path.as_ref())?;
    let mut out = BufWriter::new(file);
    write!(out, "P6\n{width} {height}\n255\n")?;
    let mut row = Vec::with_capacity(width as usize * 3);
    let rows: Box<dyn Iterator<Item = usize>> = if flip_y {
        Box::new((0..height as usize).rev())
    } else {
        Box::new(0..height as usize)
    };
    for y in rows {
        row.clear();
        let start = y * width as usize * 4;
        for pixel in rgba[start..start + width as usize * 4].chunks_exact(4) {
            row.extend_from_slice(&pixel[..3]);
        }
        out.write_all(&row)?;
    }
    out.flush()
}

/// Save an RGBA byte buffer as PNG, optionally flipping rows (OpenGL readback
/// is bottom-up).
pub fn save_png_rgba(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    rgba: &[u8],
    flip_y: bool,
) -> Result<()> {
    let expected = width as usize * height as usize * 4;
    if rgba.len() < expected {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("expected {expected} RGBA bytes, got {}", rgba.len()),
        ));
    }

    let file = File::create(path.as_ref())?;
    let out = BufWriter::new(file);
    let mut encoder = png::Encoder::new(out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Balanced);
    let mut writer = encoder.write_header().map_err(png_error)?;

    let row_len = width as usize * 4;
    if flip_y {
        let mut flipped = Vec::with_capacity(expected);
        for y in (0..height as usize).rev() {
            flipped.extend_from_slice(&rgba[y * row_len..(y + 1) * row_len]);
        }
        writer.write_image_data(&flipped).map_err(png_error)?;
    } else {
        writer.write_image_data(rgba).map_err(png_error)?;
    }
    writer.finish().map_err(png_error)
}

fn png_error(err: png::EncodingError) -> Error {
    Error::other(err)
}

/// `acidengine-<unix-seconds>.ppm` in the current directory.
pub fn default_screenshot_path() -> PathBuf {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    // Millisecond stamp plus a counter if the file somehow exists: never overwrite.
    let mut path = PathBuf::from(format!("acidengine-{ms}.ppm"));
    let mut n = 1;
    while path.exists() {
        path = PathBuf::from(format!("acidengine-{ms}-{n}.ppm"));
        n += 1;
    }
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_a_valid_ppm() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "acidengine-test-{}-{}.ppm",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let rgba = vec![
            255, 0, 0, 255, 0, 255, 0, 255, // row 0
            0, 0, 255, 255, 255, 255, 255, 255, // row 1
        ];
        save_ppm_rgba(&path, 2, 2, &rgba, true).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(bytes.starts_with(b"P6\n2 2\n255\n"));
        assert_eq!(
            &bytes[11..],
            &[0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255, 0]
        );
    }

    #[test]
    fn writes_a_valid_png() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "acidengine-test-{}-{}.png",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let rgba = vec![
            255, 0, 0, 255, 0, 255, 0, 255, // row 0
            0, 0, 255, 255, 255, 255, 255, 255, // row 1
        ];
        save_png_rgba(&path, 2, 2, &rgba, true).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]));

        let decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut decoded = vec![0; 2 * 2 * 4];
        let info = reader.next_frame(&mut decoded).unwrap();
        assert_eq!((info.width, info.height), (2, 2));
        // Flipped: the blue row is first, then green and white.
        assert_eq!(&decoded[..8], &[0, 0, 255, 255, 255, 255, 255, 255]);
    }
}
