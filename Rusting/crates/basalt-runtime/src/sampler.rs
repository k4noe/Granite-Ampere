//! Greedy + sampled token selection matching `src/kernels/cuda/sampler.cu` and `philox.cuh`
//! for the R3 parameter set: `--seed`, `--top-k`, `--top-p`, `--temperature`, greedy, and stop ids.

use crate::SessionConfig;

#[derive(Debug, Clone)]
pub struct SamplerParams {
    pub greedy: bool,
    pub seed: u64,
    pub top_k: i32,
    pub top_p: f32,
    pub temperature: f32,
    pub min_p: f32,
    pub min_keep: usize,
    pub counter: u64,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            greedy: true,
            seed: 0,
            top_k: 20,
            top_p: 0.95,
            temperature: 1.0,
            min_p: 0.0,
            min_keep: 1,
            counter: 0,
        }
    }
}

impl SamplerParams {
    pub fn from_session(cfg: &SessionConfig) -> Self {
        let greedy = cfg.greedy || cfg.temperature <= 0.0;
        Self {
            greedy,
            seed: cfg.seed,
            top_k: cfg.top_k,
            top_p: cfg.top_p,
            temperature: if greedy { 0.0 } else { cfg.temperature },
            min_p: 0.0,
            min_keep: 1,
            counter: 0,
        }
    }
}

#[inline]
fn umulhi(a: u32, b: u32) -> u32 {
    ((a as u64 * b as u64) >> 32) as u32
}

#[inline]
fn philox_round(c: &mut [u32; 4], k0: u32, k1: u32) {
    let hi0 = umulhi(0x9E3779B9, c[0]);
    let hi1 = umulhi(0xBB67AE85, c[2]);
    let lo0 = 0x9E3779B9u32.wrapping_mul(c[0]);
    let lo1 = 0xBB67AE85u32.wrapping_mul(c[2]);
    let n0 = hi1 ^ c[1] ^ k0;
    let n1 = lo1;
    let n2 = hi0 ^ c[3] ^ k1;
    let n3 = lo0;
    *c = [n0, n1, n2, n3];
}

/// Philox 4x32-10 uniform in [0, 1), exactly `philox_uniform`.
pub fn philox_uniform(seed: u64, counter: u64, purpose: u32) -> f32 {
    let mut c = [counter as u32, (counter >> 32) as u32, seed as u32, (seed >> 32) as u32];
    for i in 0..10u32 {
        philox_round(&mut c, i, purpose);
    }
    (c[0] >> 8) as f32 * (1.0f32 / 16777216.0)
}

pub struct Sampler {
    pub params: SamplerParams,
}

impl Sampler {
    pub fn new(params: SamplerParams) -> Self {
        Self { params }
    }

    pub fn from_session_config(cfg: &SessionConfig) -> Self {
        Self { params: SamplerParams::from_session(cfg) }
    }

    fn argmax(logits: &[f32]) -> u32 {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        best as u32
    }

    /// Selects the next token from one row of logits.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.params.greedy || self.params.temperature <= 0.0 {
            self.params.counter = self.params.counter.wrapping_add(1);
            return Self::argmax(logits);
        }
        // selection order: logit descending, token id ascending on a tie
        let mut list: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        list.sort_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0))
        });
        let n_vocab = list.len();
        let k = if self.params.top_k > 0 && (self.params.top_k as usize) < n_vocab {
            self.params.top_k as usize
        } else {
            n_vocab
        };
        list.truncate(k);
        let mut n_keep = k;
        // top_p on the selected list, before temperature (sampled_tail_warp)
        if self.params.top_p < 1.0 && n_keep > 0 {
            let mx = list[0].1;
            let mut ex: Vec<f64> = list.iter().map(|&(_, v)| ((v as f64) - (mx as f64)).exp()).collect();
            let mut sum = 0.0f64;
            for e in &ex {
                sum += *e;
            }
            for e in ex.iter_mut() {
                *e /= sum;
            }
            let mut cut = k;
            let mut cum = 0.0f64;
            for (i, e) in ex.iter().enumerate() {
                cum += *e;
                if cum >= self.params.top_p as f64 {
                    cut = i + 1;
                    break;
                }
            }
            if cut < self.params.min_keep {
                cut = self.params.min_keep.min(k);
            }
            n_keep = n_keep.min(cut);
        }
        if self.params.min_p > 0.0 && n_keep > 0 {
            let thresh = list[0].1 + self.params.min_p.ln();
            for i in 0..n_keep {
                if list[i].1 < thresh {
                    n_keep = i;
                    break;
                }
            }
        }
        // temperature stage
        if n_keep > 1 {
            let scale = if self.params.temperature > 0.0 { 1.0f32 / self.params.temperature } else { 0.0 };
            if scale != 1.0 {
                for i in 0..n_keep {
                    list[i].1 *= scale;
                }
            }
        }
        if n_keep == 0 {
            n_keep = 1;
        }
        let smx = list[0].1;
        let mut ex: Vec<f64> = list[..n_keep].iter().map(|&(_, v)| ((v as f64) - (smx as f64)).exp()).collect();
        let mut sum = 0.0f64;
        for e in &ex {
            sum += *e;
        }
        for e in ex.iter_mut() {
            *e /= sum;
        }
        let u = philox_uniform(self.params.seed, self.params.counter, 0);
        let mut cum = 0.0f64;
        let mut pick = list[n_keep - 1].0;
        for i in 0..n_keep {
            cum += ex[i];
            if (u as f64) < cum {
                pick = list[i].0;
                break;
            }
        }
        self.params.counter = self.params.counter.wrapping_add(1);
        pick
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_matches_reference_values() {
        // independently computed from the C++ 4x32-10 round transcription
        assert_eq!(philox_uniform(0, 0, 0), 0.9584041f32);
        assert_eq!(philox_uniform(42, 1, 0), 0.051241576f32);
        assert_eq!(philox_uniform(42, 2, 3), 0.40051216f32);
    }

    #[test]
    fn greedy_and_sampling_are_deterministic() {
        let p = SamplerParams { greedy: true, ..Default::default() };
        let mut s = Sampler::new(p.clone());
        assert_eq!(s.sample(&[0.1, 2.5, 2.5, -1.0]), 1);

        let logits = [0.5, 2.0, 1.0, -2.0, 1.5];
        for (seed, top_k, top_p, temp, expected) in [
            (12345u64, 3i32, 0.9f32, 0.8f32, vec![4u32, 4, 1, 1, 4, 1, 2, 1]),
            (999, 5, 0.8, 0.5, vec![1, 1, 1, 1, 1, 1, 1, 1]),
            (7, 0, 1.0, 1.0, vec![2, 4, 1, 1, 4, 1, 1, 2]),
        ] {
            let mut sp = SamplerParams {
                greedy: false, seed, top_k, top_p, temperature: temp, ..Default::default()
            };
            let mut sampler = Sampler::new(std::mem::take(&mut sp));
            let seq: Vec<u32> = (0..8).map(|_| sampler.sample(&logits)).collect();
            assert_eq!(seq, expected, "seed {seed} top_k {top_k} top_p {top_p} temp {temp}");
        }
    }
}
