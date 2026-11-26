//! Optional audio-reactive control signal.
//!
//! A WAV file drives a small FFT analyzer. The resulting level, bass energy
//! and beat envelope are exposed to the engine, which uses them to modulate
//! palette cycle speed and a subtle zoom pulse. This module deliberately has
//! no platform audio-capture dependency: WAV input is deterministic, easy to
//! run headless, and the `AudioModulation` hook is the integration point for
//! a live capture backend.

use std::f32::consts::TAU;
use std::fs;
use std::path::Path;

use thiserror::Error;

/// FFT window length. At 44.1 kHz this is ~23 ms of audio.
pub const FFT_SIZE: usize = 1024;

#[derive(Clone, Debug)]
pub struct AudioClip {
    /// Mono samples in `[-1, 1]` (channels were averaged).
    samples: Vec<f32>,
    sample_rate: u32,
}

impl AudioClip {
    pub fn from_wav_path(path: impl AsRef<Path>) -> Result<Self, AudioError> {
        let bytes = fs::read(path.as_ref()).map_err(AudioError::Io)?;
        decode_wav(&bytes)
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate as f64
    }

    /// Fill `out` with looping samples starting at `start`.
    fn fill_loop(&self, start: usize, out: &mut [f32]) {
        let len = self.samples.len();
        if len == 0 {
            out.fill(0.0);
            return;
        }
        let mut pos = start % len;
        let mut written = 0;
        while written < out.len() {
            let take = (len - pos).min(out.len() - written);
            out[written..written + take].copy_from_slice(&self.samples[pos..pos + take]);
            written += take;
            pos = 0;
        }
    }
}

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("failed to read audio file: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a RIFF/WAVE file")]
    NotWave,
    #[error("truncated WAV chunk {0:?}")]
    TruncatedChunk(String),
    #[error("WAV file has no fmt or data chunk")]
    MissingChunk,
    #[error("unsupported WAV format {format}; expected PCM or IEEE float")]
    UnsupportedFormat { format: u16 },
    #[error("unsupported WAV bit depth {0}; expected 8/16-bit PCM or 32-bit float")]
    UnsupportedBitDepth(u16),
    #[error("invalid WAV channel count {0}")]
    InvalidChannels(u16),
    #[error("invalid WAV sample rate")]
    InvalidSampleRate,
    #[error("WAV data chunk is empty")]
    EmptyAudio,
}

#[derive(Clone, Copy)]
struct WavFormat {
    format: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    block_align: u16,
}

/// Decode RIFF/WAVE PCM (8/16-bit) or 32-bit float into mono `f32`.
pub fn decode_wav(bytes: &[u8]) -> Result<AudioClip, AudioError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AudioError::NotWave);
    }

    let mut format = None;
    let mut data = None;
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        let declared = start.saturating_add(size);
        // Streamed/truncated files often overstate the data size; use what is there.
        let end = if id == b"data" {
            declared.min(bytes.len())
        } else {
            Some(declared)
                .filter(|end| *end <= bytes.len())
                .ok_or_else(|| {
                    AudioError::TruncatedChunk(String::from_utf8_lossy(id).into_owned())
                })?
        };

        match id {
            b"fmt " => {
                if size < 16 {
                    return Err(AudioError::TruncatedChunk("fmt".into()));
                }
                let chunk = &bytes[start..end];
                let mut audio_format = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
                let channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap());
                let sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                let block_align = u16::from_le_bytes(chunk[12..14].try_into().unwrap());
                let bits = u16::from_le_bytes(chunk[14..16].try_into().unwrap());
                // WAVE_FORMAT_EXTENSIBLE: the real format code is the first
                // two bytes of the subformat GUID.
                if audio_format == 0xFFFE && size >= 40 {
                    audio_format = u16::from_le_bytes(chunk[24..26].try_into().unwrap());
                }
                format = Some(WavFormat {
                    format: audio_format,
                    channels,
                    sample_rate,
                    bits,
                    block_align,
                });
            }
            b"data" => data = Some(&bytes[start..end]),
            _ => {}
        }

        pos = end + (size & 1);
    }

    let format = format.ok_or(AudioError::MissingChunk)?;
    let data = data.ok_or(AudioError::MissingChunk)?;
    if format.channels == 0 || format.channels > 8 {
        return Err(AudioError::InvalidChannels(format.channels));
    }
    if format.sample_rate == 0 {
        return Err(AudioError::InvalidSampleRate);
    }
    if data.is_empty() {
        return Err(AudioError::EmptyAudio);
    }

    let channels = format.channels as usize;
    let bytes_per_sample = match (format.format, format.bits) {
        (1, 8) => 1,
        (1, 16) => 2,
        (3, 32) => 4,
        (1, bits) | (3, bits) => return Err(AudioError::UnsupportedBitDepth(bits)),
        (fmt, _) => return Err(AudioError::UnsupportedFormat { format: fmt }),
    };
    let frame_bytes = bytes_per_sample * channels;
    let block_align = (format.block_align as usize).max(frame_bytes);

    let frames = data.len() / block_align;
    let mut samples = Vec::with_capacity(frames);
    for frame in 0..frames {
        let base = frame * block_align;
        let mut sum = 0.0f32;
        for ch in 0..channels {
            let offset = base + ch * bytes_per_sample;
            let sample = match (format.format, format.bits) {
                (1, 8) => (data[offset] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[offset], data[offset + 1]]) as f32 / 32768.0,
                (3, 32) => f32::from_le_bytes([
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3],
                ]),
                _ => 0.0,
            };
            sum += sample;
        }
        samples.push(sum / channels as f32);
    }
    if samples.is_empty() {
        return Err(AudioError::EmptyAudio);
    }

    Ok(AudioClip {
        samples,
        sample_rate: format.sample_rate,
    })
}

/// Modulation values consumed by the engine. All values are `0..=1` after
/// gain is applied (gain can push them to the clamp).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioModulation {
    pub level: f32,
    pub bass: f32,
    pub beat: f32,
}

impl AudioModulation {
    pub fn is_quiet(&self) -> bool {
        self.level < 1e-3 && self.bass < 1e-3 && self.beat < 1e-3
    }
}

/// WAV playback + FFT analysis driven by frame delta time.
pub struct AudioReactor {
    clip: AudioClip,
    cursor: f64,
    analyzer: Analyzer,
    window: Vec<f32>,
    gain: f32,
}

impl AudioReactor {
    pub fn new(clip: AudioClip, gain: f32) -> Result<Self, AudioError> {
        if clip.samples.is_empty() {
            return Err(AudioError::EmptyAudio);
        }
        let analyzer = Analyzer::new(clip.sample_rate);
        Ok(Self {
            clip,
            cursor: 0.0,
            analyzer,
            window: vec![0.0; FFT_SIZE],
            gain: gain.max(0.0),
        })
    }

    pub fn clip_duration_secs(&self) -> f64 {
        self.clip.duration_secs()
    }

    pub fn update(&mut self, dt: f64) -> AudioModulation {
        let start = self.cursor as usize;
        self.clip.fill_loop(start, &mut self.window);
        self.cursor += dt.max(0.0) * self.clip.sample_rate as f64;
        let total = self.clip.samples.len() as f64;
        self.cursor = self.cursor.rem_euclid(total);

        let modulations = self.analyzer.analyze(&self.window, dt);
        AudioModulation {
            level: (modulations.level * self.gain).clamp(0.0, 4.0),
            bass: (modulations.bass * self.gain).clamp(0.0, 4.0),
            beat: (modulations.beat * self.gain).clamp(0.0, 4.0),
        }
    }
}

struct Analyzer {
    hann: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
    low_range: (usize, usize),
    level: f32,
    bass: f32,
    avg_bass: f32,
    beat_env: f32,
    cooldown: f32,
    primed: bool,
}

impl Analyzer {
    fn new(sample_rate: u32) -> Self {
        let hann = (0..FFT_SIZE)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / (FFT_SIZE - 1) as f32).cos())
            .collect();
        let bin = |hz: f32| {
            ((hz * FFT_SIZE as f32 / sample_rate as f32).round() as usize)
                .clamp(1, FFT_SIZE / 2 - 1)
        };
        Self {
            hann,
            re: vec![0.0; FFT_SIZE],
            im: vec![0.0; FFT_SIZE],
            low_range: (bin(30.0), bin(180.0)),
            level: 0.0,
            bass: 0.0,
            avg_bass: 0.0,
            beat_env: 0.0,
            cooldown: 0.0,
            primed: false,
        }
    }

    fn analyze(&mut self, samples: &[f32], dt: f64) -> AudioModulation {
        debug_assert_eq!(samples.len(), FFT_SIZE);
        let dt = dt.max(0.0) as f32;

        let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
        let rms = (sum_sq / samples.len() as f32).sqrt();
        let target_level = (rms * 2.5).clamp(0.0, 1.0);
        self.level = smooth(self.level, target_level, dt, 0.45, 0.08);

        for (i, (&sample, &window)) in samples.iter().zip(self.hann.iter()).enumerate() {
            self.re[i] = sample * window;
            self.im[i] = 0.0;
        }
        fft_in_place(&mut self.re, &mut self.im);

        let (lo, hi) = self.low_range;
        let mut low_sum = 0.0;
        for k in lo..=hi {
            let re = self.re[k];
            let im = self.im[k];
            // Normalize a full-scale sine to roughly 1.0.
            low_sum += (re * re + im * im).sqrt() * 4.0 / FFT_SIZE as f32;
        }
        let bass_raw = (low_sum / (hi - lo + 1) as f32).clamp(0.0, 1.0);
        self.bass = smooth(self.bass, bass_raw, dt, 0.5, 0.12);

        // Seed the running average so the first frame isn't a spurious beat.
        if !self.primed {
            self.avg_bass = bass_raw;
            self.primed = true;
        }
        self.cooldown = (self.cooldown - dt).max(0.0);
        self.beat_env *= (-dt * 8.0).exp();
        if self.cooldown == 0.0 && bass_raw > self.avg_bass * 1.6 + 0.02 {
            self.beat_env = 1.0;
            self.cooldown = 0.18;
        }
        self.avg_bass += (bass_raw - self.avg_bass) * 0.03;

        AudioModulation {
            level: self.level,
            bass: self.bass,
            beat: self.beat_env,
        }
    }
}

fn smooth(current: f32, target: f32, dt: f32, attack: f32, release: f32) -> f32 {
    let rate = if target > current { attack } else { release };
    let blend = 1.0 - (-rate * dt * 60.0).exp();
    current + (target - current) * blend
}

/// In-place iterative radix-2 Cooley-Tukey FFT.
fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2;
    while len <= n {
        let angle = -TAU / len as f32;
        let (wlen_im, wlen_re) = angle.sin_cos();
        let mut start = 0;
        while start < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..len / 2 {
                let even = start + k;
                let odd = even + len / 2;
                let odd_re = re[odd] * w_re - im[odd] * w_im;
                let odd_im = re[odd] * w_im + im[odd] * w_re;
                let even_re = re[even];
                let even_im = im[even];
                re[even] = even_re + odd_re;
                im[even] = even_im + odd_im;
                re[odd] = even_re - odd_re;
                im[odd] = even_im - odd_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f32, sample_rate: f32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (TAU * freq * i as f32 / sample_rate).sin() * 0.8)
            .collect()
    }

    fn encode_wav_16bit_mono(samples: &[i16], sample_rate: u32) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    }

    #[test]
    fn fft_puts_a_sine_in_the_expected_bin() {
        let n = 1024;
        let rate = 1024.0;
        let samples = sine(64.0, rate, n);
        let mut re = samples.clone();
        let mut im = vec![0.0; n];
        fft_in_place(&mut re, &mut im);
        let peak = (1..n / 2)
            .max_by(|a, b| {
                let ma = re[*a] * re[*a] + im[*a] * im[*a];
                let mb = re[*b] * re[*b] + im[*b] * im[*b];
                ma.partial_cmp(&mb).unwrap()
            })
            .unwrap();
        assert_eq!(peak, 64);
    }

    #[test]
    fn decodes_16_bit_pcm_wav() {
        let samples: Vec<i16> = (0..64)
            .map(|i| ((i as f32 / 64.0) * 1000.0) as i16)
            .collect();
        let wav = encode_wav_16bit_mono(&samples, 8000);
        let clip = decode_wav(&wav).unwrap();
        assert_eq!(clip.sample_rate(), 8000);
        assert_eq!(clip.samples.len(), 64);
        assert!((clip.samples[32] - 500.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn accepts_oversized_data_chunk() {
        let mut wav = encode_wav_16bit_mono(&[100, 200, 300, 400], 8000);
        wav[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_wav(&wav).unwrap().samples.len(), 4);
    }

    #[test]
    fn rejects_non_wave_data() {
        assert!(matches!(
            decode_wav(b"not a wave"),
            Err(AudioError::NotWave)
        ));
    }

    #[test]
    fn analyzer_tracks_low_frequency_energy_and_beats() {
        let mut analyzer = Analyzer::new(8000);
        let samples = sine(60.0, 8000.0, FFT_SIZE);
        let mut modulation = AudioModulation::default();
        // Silence first: a steady tone from frame one must not count as a beat.
        analyzer.analyze(&[0.0; FFT_SIZE], 1.0 / 60.0);
        for _ in 0..10 {
            modulation = analyzer.analyze(&samples, 1.0 / 60.0);
        }
        assert!(modulation.level > 0.1, "level was {}", modulation.level);
        assert!(modulation.bass > 0.05, "bass was {}", modulation.bass);
        assert!(modulation.beat > 0.0, "onset after silence should beat");
        assert!((0.0..=1.0).contains(&modulation.level));
        assert!((0.0..=1.0).contains(&modulation.bass));
    }

    #[test]
    fn reactor_loops_audio_without_panicking() {
        let clip = AudioClip {
            samples: vec![0.1; 32],
            sample_rate: 8000,
        };
        let mut reactor = AudioReactor::new(clip, 1.0).unwrap();
        for _ in 0..100 {
            let modulation = reactor.update(1.0 / 60.0);
            assert!(modulation.level.is_finite());
            assert!(modulation.bass.is_finite());
            assert!(modulation.beat.is_finite());
        }
    }
}
