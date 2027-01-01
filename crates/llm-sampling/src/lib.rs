//! Token sampling for autoregressive language models.
//!
//! Given a vector of logits, [`Sampler::sample`] applies, in order:
//!
//! 1. temperature scaling (`logit / temperature`); a temperature of `0` means greedy decoding,
//! 2. softmax,
//! 3. top-k filtering (keep the `k` most probable tokens),
//! 4. top-p / nucleus filtering (keep the smallest prefix of sorted tokens whose
//!    cumulative probability reaches `p`),
//! 5. min-p filtering (keep tokens with probability at least `min_p * p_max`),
//! 6. renormalization and a categorical draw from a deterministic seeded RNG.
//!
//! Ties are broken by preferring the lower token index, so results are fully
//! reproducible for a given seed.

use std::fmt;

/// Small, fast, deterministic pseudo-random generator (SplitMix64).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a generator from `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64-bit pseudo-random value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0, 1)` with 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Sampling configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingConfig {
    /// Softmax temperature. `0.0` selects greedy decoding; must be `>= 0`.
    pub temperature: f32,
    /// Keep only the `k` most probable tokens. `0` disables top-k.
    pub top_k: usize,
    /// Nucleus threshold in `(0, 1]`. `1.0` disables top-p.
    pub top_p: f32,
    /// Relative probability floor in `[0, 1]`. `0.0` disables min-p.
    pub min_p: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }
}

/// Errors returned by sampling.
#[derive(Debug, Clone, PartialEq)]
pub enum SamplingError {
    /// The logits slice is empty.
    EmptyLogits,
    /// A logit is NaN.
    NanLogit(usize),
    /// Every logit is negative infinity, so no token can be chosen.
    AllMasked,
    /// Temperature is negative or NaN.
    InvalidTemperature(f32),
    /// `top_p` is outside `(0, 1]` or NaN.
    InvalidTopP(f32),
    /// `min_p` is outside `[0, 1]` or NaN.
    InvalidMinP(f32),
}

impl fmt::Display for SamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SamplingError::EmptyLogits => write!(f, "logits must not be empty"),
            SamplingError::NanLogit(i) => write!(f, "logit at index {i} is NaN"),
            SamplingError::AllMasked => write!(f, "all logits are -inf"),
            SamplingError::InvalidTemperature(t) => write!(f, "invalid temperature {t}"),
            SamplingError::InvalidTopP(p) => write!(f, "top_p must be in (0, 1], got {p}"),
            SamplingError::InvalidMinP(p) => write!(f, "min_p must be in [0, 1], got {p}"),
        }
    }
}

impl std::error::Error for SamplingError {}

/// Numerically stable softmax. `-inf` logits map to probability `0`.
pub fn softmax(logits: &[f32]) -> Result<Vec<f64>, SamplingError> {
    validate_logits(logits)?;
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f64> = logits
        .iter()
        .map(|&l| (f64::from(l) - f64::from(max)).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    for e in &mut exps {
        *e /= sum;
    }
    Ok(exps)
}

fn validate_logits(logits: &[f32]) -> Result<(), SamplingError> {
    if logits.is_empty() {
        return Err(SamplingError::EmptyLogits);
    }
    for (i, &l) in logits.iter().enumerate() {
        if l.is_nan() {
            return Err(SamplingError::NanLogit(i));
        }
    }
    if logits.iter().all(|&l| l == f32::NEG_INFINITY) {
        return Err(SamplingError::AllMasked);
    }
    Ok(())
}

/// Index of the largest logit; ties go to the lowest index. `+inf` is allowed.
pub fn argmax(logits: &[f32]) -> Result<usize, SamplingError> {
    validate_logits(logits)?;
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    Ok(best)
}

/// Indices sorted by descending probability, ties by ascending index.
fn sorted_indices(probs: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx
}

/// Computes the filtered, renormalized probability distribution for `logits`.
///
/// For greedy decoding (temperature `0`) the result is a one-hot vector at the argmax.
pub fn filtered_probs(logits: &[f32], cfg: &SamplingConfig) -> Result<Vec<f64>, SamplingError> {
    validate_logits(logits)?;
    if cfg.temperature.is_nan() || cfg.temperature < 0.0 {
        return Err(SamplingError::InvalidTemperature(cfg.temperature));
    }
    if cfg.top_p.is_nan() || cfg.top_p <= 0.0 || cfg.top_p > 1.0 {
        return Err(SamplingError::InvalidTopP(cfg.top_p));
    }
    if cfg.min_p.is_nan() || cfg.min_p < 0.0 || cfg.min_p > 1.0 {
        return Err(SamplingError::InvalidMinP(cfg.min_p));
    }

    if cfg.temperature == 0.0 {
        let mut p = vec![0.0; logits.len()];
        p[argmax(logits)?] = 1.0;
        return Ok(p);
    }

    // Scale in f64 so tiny temperatures cannot overflow finite f32 logits to infinity.
    let t = f64::from(cfg.temperature);
    let scaled: Vec<f64> = logits.iter().map(|&l| f64::from(l) / t).collect();
    let mut probs = softmax_f64(&scaled);

    let order = sorted_indices(&probs);

    // top-k
    if cfg.top_k > 0 && cfg.top_k < probs.len() {
        for &i in &order[cfg.top_k..] {
            probs[i] = 0.0;
        }
    }

    // top-p (nucleus), computed on the distribution renormalized after top-k.
    if cfg.top_p < 1.0 {
        let total: f64 = probs.iter().sum();
        let mut cumulative = 0.0;
        let mut keep = vec![false; probs.len()];
        for &i in &order {
            if probs[i] == 0.0 {
                break;
            }
            keep[i] = true;
            cumulative += probs[i] / total;
            if cumulative >= f64::from(cfg.top_p) {
                break;
            }
        }
        for (p, k) in probs.iter_mut().zip(&keep) {
            if !k {
                *p = 0.0;
            }
        }
    }

    // min-p
    if cfg.min_p > 0.0 {
        let p_max = probs[order[0]];
        let threshold = f64::from(cfg.min_p) * p_max;
        for p in &mut probs {
            if *p < threshold {
                *p = 0.0;
            }
        }
    }

    let total: f64 = probs.iter().sum();
    for p in &mut probs {
        *p /= total;
    }
    Ok(probs)
}

/// Stable softmax over pre-validated `f64` logits (`-inf` maps to probability 0).
/// If several logits are `+inf`, they share the probability mass equally.
fn softmax_f64(logits: &[f64]) -> Vec<f64> {
    let pos_inf = logits.iter().filter(|&&l| l == f64::INFINITY).count();
    if pos_inf > 0 {
        let share = 1.0 / pos_inf as f64;
        return logits
            .iter()
            .map(|&l| if l == f64::INFINITY { share } else { 0.0 })
            .collect();
    }
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

/// Draws an index from a probability distribution using `rng`.
pub fn sample_from_probs(probs: &[f64], rng: &mut SplitMix64) -> usize {
    let r = rng.next_f64();
    let mut cumulative = 0.0;
    let mut last_positive = 0;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_positive = i;
            cumulative += p;
            if r < cumulative {
                return i;
            }
        }
    }
    last_positive
}

/// Stateful sampler holding a configuration and a seeded RNG.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplingConfig,
    rng: SplitMix64,
}

impl Sampler {
    /// Creates a sampler with `config` and `seed`.
    pub fn new(config: SamplingConfig, seed: u64) -> Self {
        Self {
            config,
            rng: SplitMix64::new(seed),
        }
    }

    /// Current configuration.
    pub fn config(&self) -> &SamplingConfig {
        &self.config
    }

    /// Replaces the configuration.
    pub fn set_config(&mut self, config: SamplingConfig) {
        self.config = config;
    }

    /// Mutable access to the underlying RNG.
    pub fn rng_mut(&mut self) -> &mut SplitMix64 {
        &mut self.rng
    }

    /// Samples one token index from `logits`.
    pub fn sample(&mut self, logits: &[f32]) -> Result<usize, SamplingError> {
        let probs = filtered_probs(logits, &self.config)?;
        Ok(sample_from_probs(&probs, &mut self.rng))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(cfg: SamplingConfig, logits: &[f32], seed: u64, n: usize) -> Vec<usize> {
        let mut s = Sampler::new(cfg, seed);
        let mut c = vec![0; logits.len()];
        for _ in 0..n {
            c[s.sample(logits).unwrap()] += 1;
        }
        c
    }

    #[test]
    fn rng_is_deterministic_and_seed_dependent() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        let mut c = SplitMix64::new(43);
        let xs: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let ys: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        let zs: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
        assert_eq!(xs, ys);
        assert_ne!(xs, zs);
        let mut r = SplitMix64::new(1);
        for _ in 0..1000 {
            let v = r.next_f64();
            assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn rng_reference_value() {
        // First SplitMix64 output for seed 0.
        let mut r = SplitMix64::new(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
    }

    #[test]
    fn softmax_sums_to_one_and_is_stable() {
        let p = softmax(&[1000.0, 1001.0, 999.0]).unwrap();
        let sum: f64 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(p[1] > p[0] && p[0] > p[2]);
        let q = softmax(&[0.0, f32::NEG_INFINITY]).unwrap();
        assert_eq!(q, vec![1.0, 0.0]);
    }

    #[test]
    fn argmax_prefers_lowest_index_on_ties() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]).unwrap(), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY, 5.0]).unwrap(), 1);
    }

    #[test]
    fn temperature_zero_is_greedy() {
        let cfg = SamplingConfig { temperature: 0.0, ..Default::default() };
        let logits = [0.1, 2.0, 1.9, -3.0];
        let c = counts(cfg, &logits, 9, 50);
        assert_eq!(c, vec![0, 50, 0, 0]);
    }

    #[test]
    fn plain_sampling_matches_softmax_frequencies() {
        let logits = [2.0f32, 1.0, 0.0, -1.0];
        let p = softmax(&logits).unwrap();
        let n = 40_000;
        let c = counts(SamplingConfig::default(), &logits, 123, n);
        for i in 0..4 {
            let freq = c[i] as f64 / n as f64;
            assert!((freq - p[i]).abs() < 0.015, "token {i}: {freq} vs {}", p[i]);
        }
    }

    #[test]
    fn same_seed_same_sequence() {
        let logits = [0.5f32, 0.4, 0.3, 0.2, 0.1];
        let run = |seed| {
            let mut s = Sampler::new(SamplingConfig::default(), seed);
            (0..64).map(|_| s.sample(&logits).unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
    }

    #[test]
    fn top_k_one_is_greedy() {
        let cfg = SamplingConfig { top_k: 1, ..Default::default() };
        let c = counts(cfg, &[0.0, 0.5, 0.2], 1, 100);
        assert_eq!(c, vec![0, 100, 0]);
    }

    #[test]
    fn top_k_limits_support() {
        let cfg = SamplingConfig { top_k: 2, ..Default::default() };
        let logits = [3.0f32, 2.0, 1.0, 0.0, -5.0];
        let p = filtered_probs(&logits, &cfg).unwrap();
        assert!(p[0] > 0.0 && p[1] > 0.0);
        assert_eq!(&p[2..], &[0.0, 0.0, 0.0]);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let c = counts(cfg, &logits, 5, 2000);
        assert_eq!(c[2] + c[3] + c[4], 0);
    }

    #[test]
    fn top_k_ties_keep_lower_indices() {
        let cfg = SamplingConfig { top_k: 1, ..Default::default() };
        let p = filtered_probs(&[1.0, 1.0, 1.0], &cfg).unwrap();
        assert_eq!(p, vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn top_p_keeps_nucleus() {
        // probs roughly: 0.64, 0.24, 0.09, 0.03
        let logits = [2.0f32, 1.0, 0.0, -1.0];
        let cfg = SamplingConfig { top_p: 0.8, ..Default::default() };
        let p = filtered_probs(&logits, &cfg).unwrap();
        assert!(p[0] > 0.0 && p[1] > 0.0);
        assert_eq!(p[2], 0.0);
        assert_eq!(p[3], 0.0);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // Very small top_p keeps only the most probable token.
        let cfg = SamplingConfig { top_p: 0.01, ..Default::default() };
        let p = filtered_probs(&logits, &cfg).unwrap();
        assert_eq!(p, vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn min_p_filters_relative_to_max() {
        let logits = [3.0f32, 2.0, 1.0, 0.0];
        let base = softmax(&logits).unwrap();
        let cfg = SamplingConfig { min_p: 0.3, ..Default::default() };
        let p = filtered_probs(&logits, &cfg).unwrap();
        for i in 0..4 {
            if base[i] < 0.3 * base[0] {
                assert_eq!(p[i], 0.0, "token {i} should be filtered");
            } else {
                assert!(p[i] > 0.0, "token {i} should be kept");
            }
        }
        assert!(p[0] > 0.0);
        assert_eq!(p[3], 0.0);
    }

    #[test]
    fn low_temperature_sharpens_distribution() {
        let logits = [1.0f32, 0.0];
        let hot = filtered_probs(&logits, &SamplingConfig { temperature: 2.0, ..Default::default() }).unwrap();
        let cold = filtered_probs(&logits, &SamplingConfig { temperature: 0.5, ..Default::default() }).unwrap();
        let neutral = filtered_probs(&logits, &SamplingConfig::default()).unwrap();
        assert!(cold[0] > neutral[0] && neutral[0] > hot[0]);
    }

    #[test]
    fn tiny_temperature_does_not_produce_nan() {
        let cfg = SamplingConfig { temperature: 1e-40, ..Default::default() };
        let p = filtered_probs(&[1.0, 3.0, 2.0], &cfg).unwrap();
        assert!(p.iter().all(|v| v.is_finite()));
        assert_eq!(p, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn masked_tokens_are_never_sampled() {
        let logits = [f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY, 0.0];
        let c = counts(SamplingConfig::default(), &logits, 77, 500);
        assert_eq!(c[0] + c[2], 0);
        assert!(c[1] > 0 && c[3] > 0);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let ok = SamplingConfig::default();
        assert_eq!(filtered_probs(&[], &ok).unwrap_err(), SamplingError::EmptyLogits);
        assert_eq!(filtered_probs(&[1.0, f32::NAN], &ok).unwrap_err(), SamplingError::NanLogit(1));
        assert_eq!(
            filtered_probs(&[f32::NEG_INFINITY; 3], &ok).unwrap_err(),
            SamplingError::AllMasked
        );
        let bad_t = SamplingConfig { temperature: -1.0, ..ok };
        assert_eq!(filtered_probs(&[1.0], &bad_t).unwrap_err(), SamplingError::InvalidTemperature(-1.0));
        let bad_p = SamplingConfig { top_p: 0.0, ..ok };
        assert_eq!(filtered_probs(&[1.0], &bad_p).unwrap_err(), SamplingError::InvalidTopP(0.0));
        let bad_p2 = SamplingConfig { top_p: 1.5, ..ok };
        assert!(filtered_probs(&[1.0], &bad_p2).is_err());
        let bad_m = SamplingConfig { min_p: 1.1, ..ok };
        assert_eq!(filtered_probs(&[1.0], &bad_m).unwrap_err(), SamplingError::InvalidMinP(1.1));
    }

    #[test]
    fn single_token_vocab() {
        let mut s = Sampler::new(SamplingConfig { top_k: 5, top_p: 0.5, min_p: 0.5, ..Default::default() }, 0);
        assert_eq!(s.sample(&[0.3]).unwrap(), 0);
        s.set_config(SamplingConfig::default());
        assert_eq!(s.config().temperature, 1.0);
        let _ = s.rng_mut().next_u64();
    }

    #[test]
    fn combined_filters_compose() {
        let logits = [4.0f32, 3.5, 3.0, 1.0, 0.0, -2.0];
        let cfg = SamplingConfig { temperature: 0.8, top_k: 4, top_p: 0.9, min_p: 0.05 };
        let p = filtered_probs(&logits, &cfg).unwrap();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(p[5], 0.0);
        assert!(p.iter().filter(|&&v| v > 0.0).count() <= 4);
    }
}
