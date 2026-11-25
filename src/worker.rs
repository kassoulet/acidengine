//! Background LUT generation and swap coordination.
//!
//! The worker owns a dedicated Rayon pool and at most one in-flight request.
//! Superseded requests are cancelled between rows and the newest request is
//! started when the cancelled job unwinds, so pattern changes never block the
//! render loop and jobs cannot pile up.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rayon::ThreadPool;

use crate::lut::{self, LutSpec, SpatialLut};

/// A finished LUT plus how long generation took.
#[derive(Clone, Debug)]
pub struct GeneratedLut {
    pub lut: Arc<SpatialLut>,
    pub generation_time: Duration,
}

struct Job {
    spec: LutSpec,
    rx: Receiver<GeneratedLut>,
}

pub struct Worker {
    pool: Arc<ThreadPool>,
    job: Option<Job>,
    desired: Option<LutSpec>,
    cancel: Arc<AtomicBool>,
    threads: usize,
}

impl Worker {
    /// Create a worker pool. `threads == 0` uses the machine's core count.
    pub fn new(threads: usize) -> Result<Self> {
        let mut builder = rayon::ThreadPoolBuilder::new().thread_name(|i| format!("acid-lut-{i}"));
        if threads > 0 {
            builder = builder.num_threads(threads);
        }
        let pool = builder
            .build()
            .context("failed to create LUT worker pool")?;
        let actual_threads = pool.current_num_threads();
        Ok(Self {
            pool: Arc::new(pool),
            job: None,
            desired: None,
            cancel: Arc::new(AtomicBool::new(false)),
            threads: actual_threads,
        })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn is_busy(&self) -> bool {
        self.job.is_some() || self.desired.is_some()
    }

    /// Queue a LUT. Existing work for a different spec is cancelled.
    pub fn request(&mut self, spec: LutSpec) {
        if let Some(job) = &self.job {
            if job.spec == spec && self.desired.is_none() {
                return;
            }
            // If the in-flight job was superseded, it is cancelled and will
            // not deliver. Remember this spec as the newest request and let
            // `poll` start it once the cancelled job unwinds.
            self.desired = Some(spec);
            self.cancel.store(true, Ordering::Relaxed);
            return;
        }
        if self.desired != Some(spec) {
            self.start(spec);
        }
    }

    /// Non-blocking completion check. Returns a LUT only if it matches the
    /// latest request.
    pub fn poll(&mut self) -> Option<GeneratedLut> {
        let mut completed = None;

        if let Some(job) = &self.job {
            match job.rx.try_recv() {
                Ok(generated) => {
                    let spec = job.spec;
                    self.job = None;
                    match self.desired {
                        Some(desired) if desired != spec => {
                            // A newer request superseded this one; drop it and
                            // fall through to starting the desired spec.
                        }
                        _ => {
                            self.desired = None;
                            completed = Some(generated);
                        }
                    }
                }
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    // Cancelled generation produces no message.
                    self.job = None;
                }
            }
        }

        if self.job.is_none() {
            if let Some(spec) = self.desired.take() {
                self.start(spec);
            }
        }
        completed
    }

    /// Generate a LUT synchronously. Intended for startup and benchmarks,
    /// not for the animation loop.
    pub fn generate_blocking(&self, spec: LutSpec) -> GeneratedLut {
        let started = Instant::now();
        let lut = self.pool.install(|| lut::generate(&spec));
        GeneratedLut {
            lut: Arc::new(lut),
            generation_time: started.elapsed(),
        }
    }

    fn start(&mut self, spec: LutSpec) {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel = cancel.clone();
        let pool = self.pool.clone();
        pool.spawn(move || {
            let started = Instant::now();
            if let Some(lut) = lut::generate_cancellable(&spec, &cancel) {
                let _ = tx.send(GeneratedLut {
                    lut: Arc::new(lut),
                    generation_time: started.elapsed(),
                });
            }
        });
        self.job = Some(Job { spec, rx });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lut::{LutSize, Pattern};
    use std::time::{Duration, Instant};

    #[test]
    fn worker_completes_a_request() {
        let mut worker = Worker::new(2).unwrap();
        let spec = LutSpec::new(Pattern::Rings, LutSize::S256, 1);
        worker.request(spec);
        let deadline = Instant::now() + Duration::from_secs(5);
        let generated = loop {
            if let Some(generated) = worker.poll() {
                break generated;
            }
            assert!(Instant::now() < deadline, "worker timed out");
            std::thread::sleep(Duration::from_millis(2));
        };
        assert_eq!(generated.lut.spec(), spec);
        generated.lut.validate(256).unwrap();
    }

    #[test]
    fn newest_request_wins_when_superseding() {
        let mut worker = Worker::new(2).unwrap();
        let first = LutSpec::new(Pattern::Rings, LutSize::S256, 1);
        let second = LutSpec::new(Pattern::Waves, LutSize::S256, 2);
        worker.request(first);
        worker.request(second);
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(generated) = worker.poll() {
                assert_eq!(generated.lut.spec(), second);
                break;
            }
            assert!(Instant::now() < deadline, "worker timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(!worker.is_busy());
    }
}
