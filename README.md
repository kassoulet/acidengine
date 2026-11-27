# acidengine

High-frame-rate procedural AcidWarp-style visual synthesis in Rust, aimed at
Raspberry Pi 4 and Pi 5 (and any Linux box with EGL/GLES).

[![Effects gallery](docs/gallery/contact-sheet.png)](docs/gallery/README.md)

**[Run it in your browser](https://kassoulet.github.io/acidengine/)** · **[Effects gallery](https://kassoulet.github.io/acidengine/gallery/)** — every pattern and palette, regenerated on commit.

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

### DRM/KMS (no desktop)

On Raspberry Pi OS Lite or any bare console, render straight to the display:

```bash
sudo apt install libdrm-dev libgbm-dev libegl1-mesa-dev libgles2-mesa-dev
cargo build --release --features kms
./target/release/acidengine --kms            # first /dev/dri/card* with a display
./target/release/acidengine --kms --drm-device /dev/dri/card1
```

It uses the display's preferred mode (`--width/--height` are ignored) and is
paced by the display refresh via page flips (`--vsync` has no effect; `--fps`
adds a cap). Run it from a text console or SSH with no desktop running, as a
user in the `video` group: another process holding DRM master makes it fail
with a "set CRTC" error. Keys are read from the terminal (same letters as the
window mode, arrows for speed/next, `q`/Esc or Ctrl+C to quit); the console's
original mode is restored on exit.

## CLI

```
acidengine [OPTIONS]

--lut <256|1024|4096>     LUT resolution and palette length (default 1024)
--pattern <NAME|random>   rings, tunnel, rosette, moire, waves, xorgrid, logspiral,
                          vortex, kaleidoscope, starburst, domainwarp, plasma,
                          lissajous, diamond, orbit, mandelbrot, julia,
                          burningship, mandelbox, apollonian, sierpinski,
                          newton, phoenix, fbm, voronoi
--palette <NAME>          classic, sunset, ice, neon, mono, harmonic
--cycle-speed <CYCLES>    palette cycles per second (default 0.12)
--crossfade <SECONDS>     pattern cross-fade duration (default 1.8)
--auto-cycle <SECONDS>    automatic pattern change interval, 0 disables (default 20)
--fps <N>                 frame-rate cap, 0 = uncapped (default 0)
--vsync <on|off>          swap interval (default on)
--width/--height <PX>     window or headless frame size (default 1280x720)
--threads <N>             LUT worker threads, 0 = all cores
--seed <N>                procedural variation seed
--param <PATTERN.KEY=VAL> override a pattern parameter (repeatable, see below)
--list-params             list every tunable pattern parameter key
--center-x/--center-y     initial warp origin in 0..1 (default 0.5/0.5)
--zoom <FLOAT>            initial zoom, >1 zooms in (default 1)
--rotation <DEGREES>      initial rotation (default 0)
--audio-file <WAV>        WAV input driving audio-reactive modulation
--audio-gain <GAIN>       audio modulation multiplier
--headless                software-render a fixed number of frames, no window
--frames <N>              frames for headless/benchmark mode (default 300)
--dump-frame <PATH>       write one PPM frame and exit
--gallery [DIR]           render every effect and palette into DIR (default docs/gallery)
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
  lut.rs             LUT sizes, u16 buffers, 25 pattern generators, warp transform
  palette.rs         cyclic multi-stop/harmonic palettes, interpolation, sampling
  worker.rs          dedicated Rayon pool, cancellable LUT jobs, prefetch slot
  engine.rs          cycling, auto pattern changes, double-buffered cross-fades
  gallery.rs         deterministic effect thumbnails, contact sheet, HTML/Markdown
  audio.rs           WAV decode, radix-2 FFT, bass/beat modulation
  render/
    gl_core.rs       windowing-independent GLES 3.0 draw path (shared)
    gl.rs            winit + glutin/EGL window around gl_core
    kms.rs           DRM/KMS + GBM + EGL output around gl_core (`kms` feature)
    software.rs      headless renderer mirroring the shader
    image.rs         PPM frame dumps
    shaders/         acid.vert / acid.frag
  bench.rs           benchmark mode
  cli.rs             clap args, headless loop, winit application loop
  kms_app.rs         terminal-driven loop for --kms
```

### Pattern bank

All spatial equations map a normalized phase to `0..N-1` index space. Pattern
parameters are derived deterministically from `--seed`, so every seed variation
is repeatable and testable.

- `rings`, `tunnel`, `rosette`, `waves`, `xorgrid` — the original AcidWarp-style
  geometry set.
- `moire` — dual-centre ring interference `fract(f1*r1 + f2*r2)`.
- `logspiral` — constant-angle logarithmic spiral `(k*ln(max(r,1e-4)) + m*theta)/2pi`.
- `vortex` — radial twist before a periodic wave.
- `kaleidoscope` — mirrored angular sectors forming mandala geometry.
- `starburst` — sharpened angular rays crossed with concentric rings.
- `domainwarp` — sine/cosine domain-warped grid.
- `plasma` — four-wave demoscene plasma sum.
- `lissajous` — nested sine/cosine Lissajous web.
- `diamond` — Lp / Chebyshev distance rings (diamonds through rounded squares).
- `orbit` — 3–5 fold iterations with an orbit-trap distance field.

Fractal fields bake the escape-time or fold distance once into the LUT, then
let palette cycling animate the level sets:

- `mandelbrot` — smooth (renormalised) escape count `n + 1 - ln(ln|z|)/ln 2`
  with a seeded window, iteration cap and cycle density.
- `julia` — the same smooth count with a fixed complex seed `c` and `z0 = u + iv`.
- `burningship` — `z <- (|Re z| + i|Im z|)^2 + c`, giving asymmetric ridges and
  spires.
- `mandelbox` — 8–12 box/sphere-fold iterations with a smooth escape count and an orbit-trap interior.
- `apollonian` — repeated circle inversion plus fundamental-cell folding, mapped
  through the minimum distance to the inversion circle.
- `sierpinski` — triangle reflection folds with an outward scale, mapped through
  the minimum orbit-trap distance.
- `newton` — Newton basins of z^n − 1 (n = 3–8): converged root plus banded iteration count.
- `phoenix` — Phoenix fractal z² + c + p·z_prev with a smooth escape count.
- `fbm` — fractal value noise, blendable towards ridged noise.
- `voronoi` — cellular noise mapped through F1 and the F2 − F1 cell-wall distance.

`--list` prints the canonical names; aliases such as `vortex_twist`, `hyperbolic_kaleidoscope`, `domain_warp_grid`, `diamond_rings`, `orbit_trap_fold`, `smooth_mandelbrot`, `julia_set`, `burning_ship`, `mandelbox_fold`, `apollonian_inversion` and `sierpinski_fold`, `newton_basins`, `phoenix_fractal`, `clouds` and `cellular` are accepted as well.

## Web version

The same LUT generators, palettes and GLES shader run in the browser
(WASM + WebGL2) at <https://kassoulet.github.io/acidengine/>, with live
controls for pattern, palette, LUT size, cycle speed, cross-fade, auto-change,
seed and every pattern parameter (state is kept in the URL hash). Without
threads, LUTs are generated a few rows per frame and cross-faded in.

```bash
wasm-pack build --release --target web --out-dir web/pkg --no-default-features --features web
python3 -m http.server -d web   # then open http://localhost:8000
```

## Effects gallery

Every built-in pattern rendered by the software renderer from the same
256-entry LUT and seed:

[![Effects gallery contact sheet](docs/gallery/contact-sheet.png)](docs/gallery/README.md)

The committed [`docs/gallery`](docs/gallery) directory contains the contact
sheet, one PNG per effect, palette strips, and a
[self-contained HTML page](docs/gallery/index.html). `acidengine --gallery
[DIR]` regenerates it deterministically. The `effects-gallery` pre-commit hook
runs that command and stages the result whenever a generator, palette or the
software renderer changes, so the gallery never drifts from the code.

### Pattern parameters

Every pattern resolves its tunables from `--seed` once per LUT. Any of them can
be overridden from the CLI with a repeatable `--param pattern.key=value` flag;
unmentioned parameters keep their seed-derived defaults. Overrides follow a
pattern through automatic cycling, and `--list-params` prints the canonical key
names. Values are validated at startup (finite and in range).

```bash
# Seashore-style Mandelbrot window with a finer escape count
acidengine --pattern mandelbrot \
  --param mandelbrot.center_u=-0.745 --param mandelbrot.center_v=0.11 \
  --param mandelbrot.scale=0.32 --param mandelbrot.max_iter=128 \
  --param mandelbrot.alpha=0.09

# A dendrite Julia set and a slower, wider orbit trap
acidengine --pattern julia --param julia.c_re=-0.4 --param julia.c_im=0.6
acidengine --pattern orbit --param orbit.iterations=12 --param orbit.kappa=8
```

Keys and accepted ranges (angles are radians; `iterations`, `sectors`,
`max_iter` and `metric` are rounded to integers):

| Pattern | Keys (range) |
| --- | --- |
| `rings` | `frequency` 0.5–64, `wobble` 0–1, `wobble_harmonic` 0–32, `twist` −8–8, `phase` 0–1 |
| `tunnel` | `depth` 0–2, `near` 0.001–1, `twist` −8–8, `ripple_frequency` 0–32, `ripple` 0–4, `phase` 0–1 |
| `rosette` | `arms` 1–32, `lobes` 1–24, `radial_frequency` 0–16, `lobe_amplitude` 0–4, `phase` 0–1 |
| `moire` | `center1_u`/`center1_v`/`center2_u`/`center2_v` −2–2, `frequency1`/`frequency2` 0–64 |
| `waves` | `frequency_u`/`frequency_v` 0–64, `angle` 0–2π, `mix_amplitude` 0–8, `mix_frequency_u`/`mix_frequency_v` −64–64, `phase` −2π–2π |
| `xorgrid` | `cell_divisor` 2–256 |
| `logspiral` | `tightness` 0–32, `arms` 0–32 |
| `vortex` | `alpha` 0–16, `beta` 0–16, `radial_frequency` 0–64, `angular_frequency` 0–32 |
| `kaleidoscope` | `sectors` 3–64, `frequency_a`/`frequency_b` 0–64 |
| `starburst` | `sharpness` 0.1–8, `density` 0–64 |
| `domainwarp` | `delta` 0–2, `omega_x`/`omega_y` 0–16, `frequency_x`/`frequency_y` 0–64 |
| `plasma` | `a`, `b`, `c`, `d` 0–32 |
| `lissajous` | `mx`/`my` 0–8, `nx`/`ny` 0–32 |
| `diamond` | `metric` 0–3 (0=L1, 1=L2, 2=L6, 3=Chebyshev), `density` 0–64 |
| `orbit` | `fold_u`/`fold_v` 0–4, `iterations` 1–64, `kappa` 0–128 |
| `mandelbrot`, `burningship` | `center_u`/`center_v` −3–3, `scale` 0.001–8, `rotation` −2π–2π, `max_iter` 8–4096, `alpha` 0.0001–4 |
| `julia` | `c_re`/`c_im` −2–2, `scale` 0.001–8, `rotation` −2π–2π, `max_iter` 8–4096, `alpha` 0.0001–4 |
| `mandelbox` | `sigma` 1.01–8, `translate_u`/`translate_v` −4–4, `iterations` 1–64, `beta` 0.0001–4 (cycle density), `rotation` −2π–2π |
| `apollonian` | `a`/`b` −2–2, `r_inv` 0.001–4, `iterations` 1–64, `kappa` 0–256, `rotation` −2π–2π |
| `sierpinski` | `vertex_u`/`vertex_v` −4–4, `iterations` 1–24, `gamma` 0–64, `rotation` −2π–2π |
| `newton` | `degree` 3–8, `scale` 0.001–8, `rotation` −2π–2π, `max_iter` 8–4096, `alpha` 0.0001–4 |
| `phoenix` | `c_re` −2–2, `memory` −1–1, `scale` 0.001–8, `rotation` −2π–2π, `max_iter` 8–4096, `alpha` 0.0001–4 |
| `fbm` | `frequency` 0.1–32, `octaves` 1–10, `gain` 0–1, `ridge` 0–1, `bands` 0–16 |
| `voronoi` | `frequency` 0.5–64, `jitter` 0–1, `alpha` 0–16, `beta` 0–16 |

`alpha` is the cycle density `fract(alpha * nu)` for the escape-time fields;
`scale` is the half-width of the sampled complex window (smaller zooms in);
`metric` selects the diamond distance norm; and `iterations` caps the fold or
escape loop. Raise `max_iter` only when you accept the extra LUT-build cost —
4096 at high iteration counts is best left to the background worker.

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
parallel output, single-vs-parallel equality, parameter override validation,
palette smoothness and wrap, FFT bin accuracy, WAV decoding, PPM output, and
the worker swap logic.

## Raspberry Pi notes

- Use a 64-bit Pi OS image; the EGL/GLES stack is much healthier on 64-bit.
- Pi 4 (VideoCore VI) exposes GLES 3.0/3.1, which is everything acidengine
  needs (R16UI and `texelFetch`).
- Pi 5 (VideoCore VII) has more headroom; 1024 at 60 FPS is easy and 4096 is
  practical if you have the memory bandwidth.
- Without a desktop use `--kms` (build with `--features kms`, see above). It has
  not been validated on real Pi hardware yet; under a desktop, `cage` gives a
  kiosk-style full-screen setup instead.
- For maximum FPS use `--lut 256 --fps 0 --vsync off` and let the palette
  cycling carry the motion.
- For deterministic screenshots/benchmarks use `--headless --dump-frame
  frame.ppm` (works over SSH, no GPU required).
