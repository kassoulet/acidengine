Build a standalone Rust application named `acidengine` designed for high-frame-rate (60+ FPS) procedural AcidWarp-style visual synthesis on Raspberry Pi 4 and Raspberry Pi 5.

## 1. Core Architecture & Rendering Pipeline
- **Spatial LUT + Palette Cycling**: Precompute 2D spatial phase lookup tables where each pixel stores a fixed phase index, paired with a 1D color palette buffer. Animate each frame by shifting a palette cycle offset and sampling the palette via the spatial index rather than evaluating per-pixel trigonometry every frame.
- **Target LUT Scales**: Support `1024x1024` spatial LUTs with a `1024`-entry 1D palette (`u16` indices) as the default sweet spot, with configurable support for `256x256` / `256` (classic retro) and `4096x4096` / `4096` (high-precision / deep zoom).
- **Rendering Backend**: Target Linux / Raspberry Pi OS with low-overhead graphics output (OpenGL ES / EGL / DRM-KMS or a clean window/GL context abstraction) and keep rendering decoupled from LUT generation.
- **Zero-Stutter Pattern Generation**: Generate new spatial LUTs on a background thread pool (e.g., `rayon` or worker threads) so pattern switches and cross-fades never block the main render loop. Support double-buffered LUT cross-fading (`pattern_a`, `pattern_b`, mix factor) and dynamic warp center / zoom / rotation parameters.

## 2. Procedural Equations & Palettes
- Implement a library of deterministic procedural generators (rings, tunnel, polar rosettes, interference/moire, waves, XOR/grid warps, logarithmic spirals) mapped cleanly onto the target index range (`0..N-1`).
- Implement smooth 1D palettes (e.g., `1024` or `4096` RGBA entries) built from multi-stop gradients or cyclic harmonic color curves to avoid harsh banding.
- Support live parameter tweaks: palette cycle speed, cross-fade duration, warp origin offset, scale/zoom factor, and optional audio-reactive modulation hooks (e.g., FFT/beat energy driving cycle speed or pulse if an audio source is enabled).

## 3. CLI, Configuration & Controls
- Provide a clean CLI (`clap`) with flags for LUT resolution (`256`, `1024`, `4096`), target FPS/vsync mode, initial pattern, cycle speed, auto-cycle interval, and benchmark/headless mode.
- Support keyboard/input controls (cycle pattern, switch palette, pause/resume cycling, adjust speed, reset warp center, trigger screenshot/frame dump, or quit).
- Include a built-in benchmark mode that measures and reports LUT generation time (single-thread vs. multi-thread), upload time, and sustained frame times/FPS.

## 4. Engineering Quality & Structure
- Organize into clean, modular Rust modules:
  - `lut`: spatial pattern generators and `u16` buffer management
  - `palette`: 1D palette synthesis, interpolation, and cycling state
  - `render`: GL/shader setup, texture uploads (`R16UI` + 1D palette texture), and cross-fade shader
  - `worker`: background LUT generation and swap/cross-fade coordinator
  - `cli`: argument parsing and runtime loop
- Prioritize minimal dependencies, predictable memory allocations, clear error handling (`thiserror` / `anyhow`), and unit tests verifying index bounds (`< palette_len`) and deterministic output across all LUT sizes.
- Provide `Cargo.toml`, full source files, shaders, and brief Raspberry Pi build/run notes.
