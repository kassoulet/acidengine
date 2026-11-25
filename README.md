# acidengine

High-frame-rate procedural AcidWarp-style visual synthesis in Rust, aimed at
Raspberry Pi 4 and Pi 5 (and any Linux box with EGL/GLES).

The animation path is a spatial phase LUT plus palette cycling:

- each LUT pixel stores a `u16` phase index into a matching-length 1D palette;
- a frame only advances a palette cycle offset and (optionally) a cross-fade
  mix between two LUTs;
- new LUTs are generated on a background Rayon pool and never block rendering;
- the GLES shader does the warp, index cross-fade and palette lookup on the GPU.

## Quick start

```bash
# Debian / Raspberry Pi OS (64-bit Bookworm recommended)
sudo apt update
sudo apt install build-essential pkg-config libegl1 libgles2 \
    libxkbcommon0 libwayland-client0 libxcursor1 libxrandr2 libxi6

cargo build --release
./target/release/acidengine                      # 1024 LUT, GLES window
./target/release/acidengine --lut 256            # classic retro / max FPS
./target/release/acidengine --lut 4096 --fps 60  # precision LUT, capped
```

Run on the Pi desktop (X11 or Wayland) so an EGL window surface is available.
For a kiosk, a minimal Wayland compositor such as `cage` works well:

```bash
cage -- ./target/release/acidengine --fullscreen --lut 1024
```

If there is no display (SSH, no compositor), use `--headless` or `--benchmark`.
The GL backend is behind the default `gl` feature; build with
`--no-default-features` for a headless-only binary.

## CLI

```
acidengine [OPTIONS]

--lut <256|1024|4096>     LUT resolution and palette length (default 1024)
--pattern <NAME|random>   rings, tunnel, rosette, moire, waves, xorgrid, logspiral
--palette <NAME>          classic, sunset, ice, neon, mono, harmonic
--cycle-speed <CYCLES>    palette cycles per second (default 0.12)
--crossfade <SECONDS>     pattern cross-fade duration (default 1.8)
--auto-cycle <SECONDS>    automatic pattern change interval, 0 disables (default 20)
--fps <N>                 frame-rate cap, 0 = uncapped (default 0)
--vsync <on|off>          swap interval (default on)
--width/--height <PX>     window or headless frame size (default 1280x720)
--threads <N>             LUT worker threads, 0 = all cores
--seed <N>                procedural variation seed
--center-x/--center-y     initial warp origin in 0..1 (default 0.5/0.5)
--zoom <FLOAT>            initial zoom, >1 zooms in (default 1)
--rotation <DEGREES>      initial rotation (default 0)
--audio-file <WAV>        WAV input driving audio-reactive modulation
--audio-gain <GAIN>       audio modulation multiplier
--headless                software-render a fixed number of frames, no window
--frames <N>              frames for headless/benchmark mode (default 300)
--dump-frame <PATH>       write one PPM frame and exit
--benchmark               LUT/upload/frame benchmark
--stats                   print FPS once per second in window mode
--list                    list patterns and palettes
--fullscreen              borderless fullscreen
```

### Keyboard controls

| Key | Action |
| --- | --- |
| `N` / `Right` | next pattern |
| `P` | next palette |
| `Space` | pause/resume palette and auto cycling |
| `Up` / `Down` | palette cycle speed up/down |
| `R` | reset warp origin/zoom/rotation |
| `Z` / `X` | zoom in / out |
| `[` / `]` | rotate |
| `I` / `J` / `K` / `L` | pan the warp origin (up/left/down/right) |
| `,` / `.` | shorter / longer cross-fade |
| `S` | save a screenshot (`acidengine-<unix>.ppm`) |
| `H` | print the key map |
| `Q` / `Esc` | quit |

`--dump-frame` writes a standard binary PPM (`P6`), viewable with
ImageMagick, GIMP, or ffmpeg without extra dependencies.

## What gets measured

`--benchmark` reports:

- LUT generation time for every pattern, single-threaded vs the Rayon pool
  (and verifies both outputs are byte-identical);
- palette synthesis cost;
- upload staging cost — the CPU-side copy of the `R16UI` LUT bytes that feeds
  `glTexSubImage2D`. The driver/Pi-specific GPU transfer is not included in
  that number;
- sustained frame times (average / p95 / p99 / min / max / FPS) for the
  software renderer at the requested resolution;
- LUT index-bound validation (`< palette_len`).

On a Pi, the GL backend is the one to watch for real FPS; the software numbers
are a portable baseline.

## Architecture

```
src/
  main.rs            thin binary entry point
  lib.rs             module exports
  lut.rs             LUT sizes, u16 buffers, 7 pattern generators, warp transform
  palette.rs         cyclic multi-stop/harmonic palettes, interpolation, sampling
  worker.rs          dedicated Rayon pool, cancellable LUT jobs, prefetch slot
  engine.rs          cycling, auto pattern changes, double-buffered cross-fades
  audio.rs           WAV decode, radix-2 FFT, bass/beat modulation
  render/
    gl.rs            winit + glutin/EGL + glow, GLES 3.0 draw path
    software.rs      headless renderer mirroring the shader
    image.rs         PPM frame dumps
    shaders/         acid.vert / acid.frag
  bench.rs           benchmark mode
  cli.rs             clap args, headless loop, winit application loop
```

### Rendering details

- LUT textures: `GL_R16UI` (NEAREST, clamp) — one index per pixel.
- Palette texture: `N x 1` `RGBA8`, `GL_LINEAR`, `REPEAT` in S. GLES has no 1D
  texture target, so this is the 1D palette texture with a `0.5` texel offset.
- Cross-fade shader: samples LUT A and B, mixes the indices, then indexes the
  cycled palette. The warp (origin, rotation, zoom) is also applied in the
  shader, so changing it costs nothing per frame.
- The 4096 LUT is 32 MiB; with two LUTs plus one prefetched LUT peak usage is
  about 96 MiB. Pi 4/5 handle this comfortably, but 1024 is the recommended
  default.

### Audio-reactive hooks

`--audio-file song.wav` decodes mono (8/16-bit PCM or 32-bit float), loops it,
and runs a 1024-point FFT per frame. Overall level speeds up the palette
cycle, bass adds a zoom pulse, and detected beats add a short pulse. The
`AudioModulation { level, bass, beat }` struct is the hook for a live capture
backend if one is added later.

## Tests

```bash
cargo test                        # includes GL code compilation
cargo test --no-default-features  # core LUT/palette/audio tests only
```

Tests cover palette/LUT bounds for every size and pattern, deterministic
parallel output, single-vs-parallel equality, palette smoothness and wrap,
FFT bin accuracy, WAV decoding, PPM output, and the worker swap logic.

## Raspberry Pi notes

- Use a 64-bit Pi OS image; the EGL/GLES stack is much healthier on 64-bit.
- Pi 4 (VideoCore VI) exposes GLES 3.0/3.1, which is everything acidengine
  needs (R16UI and `texelFetch`).
- Pi 5 (VideoCore VII) has more headroom; 1024 at 60 FPS is easy and 4096 is
  practical if you have the memory bandwidth.
- DRM/KMS without a compositor is not implemented; EGL windowing under X11 or
  Wayland is the supported path. `cage` gives a kiosk-style full-screen setup.
- For maximum FPS use `--lut 256 --fps 0 --vsync off` and let the palette
  cycling carry the motion.
- For deterministic screenshots/benchmarks use `--headless --dump-frame
  frame.ppm` (works over SSH, no GPU required).
