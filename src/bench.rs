//! Built-in benchmark: single vs multi-thread LUT generation, CPU-side
//! upload staging, and sustained software frame times.

use std::time::Instant;

use anyhow::{bail, Context, Result};

use crate::cli::{print_frame_stats, Args};
use crate::engine::Engine;
use crate::lut::{self, LutSpec, Pattern};
use crate::palette::Palette;
use crate::render::SoftwareRenderer;
use crate::worker::Worker;

pub fn run(args: &Args) -> Result<()> {
    let size = args.lut;
    let n = size.dimension();
    let pattern = args.initial_pattern();
    let overrides = args.pattern_overrides()?;
    let worker = Worker::new(args.threads)?;
    let palette = Palette::generate(args.palette, n);

    println!("acidengine benchmark");
    println!(
        "LUT {}x{} | palette {} entries | {} worker threads | seed {}",
        n,
        n,
        palette.len(),
        worker.threads(),
        args.seed
    );
    if size == crate::lut::LutSize::S4096 {
        println!("note: 4096 LUTs are 32 MiB each; single-thread timings are expected to be slow");
    }

    let palette_started = Instant::now();
    let palette_reps = 5;
    for _ in 0..palette_reps {
        let _ = Palette::generate(args.palette, n);
    }
    println!(
        "palette synthesis: {:.3} ms per {} entries",
        palette_started.elapsed().as_secs_f64() * 1000.0 / palette_reps as f64,
        n
    );

    println!();
    println!(
        "{:<12} {:>14} {:>14} {:>10}",
        "pattern", "single (ms)", "parallel (ms)", "speedup"
    );
    let reps = if size == crate::lut::LutSize::S4096 {
        1
    } else {
        2
    };
    let mut single_total = 0.0;
    let mut parallel_total = 0.0;
    let mut sample: Option<crate::lut::SpatialLut> = None;

    for pattern in Pattern::ALL {
        let spec = LutSpec::with_overrides(pattern, size, args.seed, &overrides);
        let mut single_ms = f64::MAX;
        let mut parallel_ms = f64::MAX;
        for _ in 0..reps {
            let started = Instant::now();
            let single = lut::generate_single(&spec);
            single_ms = single_ms.min(started.elapsed().as_secs_f64() * 1000.0);

            let started = Instant::now();
            let parallel = worker.generate_blocking(spec);
            parallel_ms = parallel_ms.min(started.elapsed().as_secs_f64() * 1000.0);

            // The parallel path must agree with the deterministic reference.
            if single.indices() != parallel.lut.indices() {
                bail!("parallel LUT generation diverged from single-threaded for {pattern}");
            }
            sample = Some(single);
        }
        single_total += single_ms;
        parallel_total += parallel_ms;
        println!(
            "{:<12} {:>14.2} {:>14.2} {:>9.2}x",
            pattern.as_str(),
            single_ms,
            parallel_ms,
            single_ms / parallel_ms.max(1e-9)
        );
    }
    let patterns = Pattern::ALL.len() as f64;
    println!(
        "{:<12} {:>14.2} {:>14.2} {:>9.2}x",
        "average",
        single_total / patterns,
        parallel_total / patterns,
        single_total / parallel_total.max(1e-9)
    );

    let lut = sample.context("internal error: no LUT generated")?;
    lut.validate(n)?;
    println!("index bounds: OK (all entries < {n})");

    // CPU staging copy: the cost of handing the LUT bytes to the driver.
    // Actual glTexSubImage2D time is driver/Pi-model specific; this isolates
    // the predictable CPU-side portion.
    let bytes = lut.as_bytes();
    let mut staging = vec![0u8; bytes.len()];
    let staging_reps = 50;
    let started = Instant::now();
    for _ in 0..staging_reps {
        staging.copy_from_slice(std::hint::black_box(bytes));
        std::hint::black_box(&staging);
    }
    let staging_ms = started.elapsed().as_secs_f64() * 1000.0 / staging_reps as f64;
    println!(
        "upload staging: {:.3} ms per {:.1} MiB copy (CPU side)",
        staging_ms,
        bytes.len() as f64 / (1024.0 * 1024.0)
    );

    // Sustained frame loop. Software rendering is the portable lower bound;
    // the GL backend moves the warp/palette work onto the GPU.
    let mut config = args.engine_config()?;
    config.pattern = pattern;
    config.auto_cycle_secs = 0.0;
    let mut engine = Engine::new(config)?;
    let mut renderer = SoftwareRenderer::new(args.width, args.height)?;
    println!(
        "sustained frames: software {}x{}, {} frames at simulated 60 Hz",
        args.width, args.height, args.frames
    );

    for _ in 0..10 {
        engine.tick(1.0 / 60.0);
        let frame = engine.frame();
        renderer.render(&frame);
    }

    let frames = args.frames as usize;
    let mut times = Vec::with_capacity(frames);
    let wall_started = Instant::now();
    for _ in 0..frames {
        let frame_started = Instant::now();
        engine.tick(1.0 / 60.0);
        let frame = engine.frame();
        renderer.render(&frame);
        times.push(frame_started.elapsed());
    }
    let wall = wall_started.elapsed();
    print_frame_stats("sustained (software)", &times, wall);

    if let Some(audio) = engine.audio() {
        println!(
            "audio loop: {:.2}s WAV input, gain {:.2}",
            audio.clip_duration_secs(),
            args.audio_gain
        );
    }
    Ok(())
}
