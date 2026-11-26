//! Runtime loop for the compositor-free DRM/KMS backend (`--kms`).
//!
//! Keys come from the controlling terminal (the Linux console or SSH), so the
//! mapping mirrors the window mode; arrow keys arrive as escape sequences.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::cli::{Args, KEYS_HELP};
use crate::engine::{Command, Engine};
use crate::render::default_screenshot_path;
use crate::render::kms::KmsRenderer;

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

/// Non-canonical, non-blocking, no-echo stdin; restored on drop.
struct RawTerminal(libc::termios);

impl RawTerminal {
    fn new() -> Option<Self> {
        unsafe {
            if libc::isatty(0) == 0 {
                return None;
            }
            let mut orig: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(0, &mut orig) != 0 {
                return None;
            }
            let mut raw = orig;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO);
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 0;
            (libc::tcsetattr(0, libc::TCSANOW, &raw) == 0).then_some(Self(orig))
        }
    }

    fn read(&self, buf: &mut [u8]) -> usize {
        let n = unsafe { libc::read(0, buf.as_mut_ptr().cast(), buf.len()) };
        n.max(0) as usize
    }
}

impl Drop for RawTerminal {
    fn drop(&mut self) {
        unsafe { libc::tcsetattr(0, libc::TCSANOW, &self.0) };
    }
}

enum Key {
    Command(Command),
    Screenshot,
    Help,
    Quit,
}

fn parse_keys(bytes: &[u8]) -> Vec<Key> {
    let mut keys = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let key = match bytes[i] {
            0x1b if bytes.get(i + 1) == Some(&b'[') => {
                let code = bytes.get(i + 2).copied();
                i += 2;
                match code {
                    Some(b'A') => Key::Command(Command::Faster),
                    Some(b'B') => Key::Command(Command::Slower),
                    Some(b'C') => Key::Command(Command::NextPattern),
                    _ => {
                        i += 1;
                        continue;
                    }
                }
            }
            0x1b => Key::Quit,
            b'q' | b'Q' => Key::Quit,
            b's' | b'S' => Key::Screenshot,
            b'h' | b'H' => Key::Help,
            b'n' | b'N' => Key::Command(Command::NextPattern),
            b'p' | b'P' => Key::Command(Command::NextPalette),
            b' ' => Key::Command(Command::TogglePause),
            b'+' | b'=' => Key::Command(Command::Faster),
            b'-' => Key::Command(Command::Slower),
            b'r' | b'R' => Key::Command(Command::ResetWarp),
            b'z' | b'Z' => Key::Command(Command::ZoomIn),
            b'x' | b'X' => Key::Command(Command::ZoomOut),
            b'[' => Key::Command(Command::RotateLeft),
            b']' => Key::Command(Command::RotateRight),
            b'i' | b'I' => Key::Command(Command::PanUp),
            b'k' | b'K' => Key::Command(Command::PanDown),
            b'j' | b'J' => Key::Command(Command::PanLeft),
            b'l' | b'L' => Key::Command(Command::PanRight),
            b',' => Key::Command(Command::CrossfadeFaster),
            b'.' => Key::Command(Command::CrossfadeSlower),
            _ => {
                i += 1;
                continue;
            }
        };
        keys.push(key);
        i += 1;
    }
    keys
}

pub fn run(args: &Args) -> Result<()> {
    let mut engine = Engine::new(args.engine_config()?)?;
    let mut kms = KmsRenderer::create(args.drm_device.as_deref(), args.lut)?;
    eprintln!("acidengine KMS GL: {}", kms.gl_info());
    println!(
        "acidengine KMS: {}x{} | LUT {} | {} threads | pattern {} | palette {}",
        kms.width,
        kms.height,
        engine.size(),
        engine.worker_threads(),
        engine.pattern(),
        engine.palette_kind()
    );

    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
    let terminal = RawTerminal::new();
    let frame_interval = (args.fps > 0).then(|| Duration::from_secs_f64(1.0 / args.fps as f64));
    let mut screenshot: Option<PathBuf> = None;
    let mut last = Instant::now();
    let mut keybuf = [0u8; 32];

    while !STOP.load(Ordering::Relaxed) {
        let started = Instant::now();
        let dt = (started - last).as_secs_f64().clamp(0.0, 0.25);
        last = started;

        engine.tick(dt);
        kms.draw(&engine.frame())?;
        if let Some(path) = screenshot.take() {
            match kms.screenshot(&path) {
                Ok(()) => eprintln!("saved screenshot {}", path.display()),
                Err(err) => eprintln!("screenshot failed: {err:#}"),
            }
        }
        kms.present()?;

        if let Some(interval) = frame_interval {
            if let Some(rest) = interval.checked_sub(started.elapsed()) {
                std::thread::sleep(rest);
            }
        }

        if let Some(term) = &terminal {
            let n = term.read(&mut keybuf);
            for key in parse_keys(&keybuf[..n]) {
                match key {
                    Key::Command(cmd) => engine.handle(cmd),
                    Key::Screenshot => screenshot = Some(default_screenshot_path()),
                    Key::Help => println!("{KEYS_HELP}"),
                    Key::Quit => return Ok(()),
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_letters_and_arrow_sequences() {
        let keys = parse_keys(b"n\x1b[Aq");
        assert!(matches!(keys[0], Key::Command(Command::NextPattern)));
        assert!(matches!(keys[1], Key::Command(Command::Faster)));
        assert!(matches!(keys[2], Key::Quit));
        assert!(matches!(parse_keys(b"\x1b")[0], Key::Quit));
        assert!(parse_keys(b"\x1b[Z").is_empty());
    }
}
