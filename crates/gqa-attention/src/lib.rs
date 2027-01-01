//! Scaled dot-product attention with grouped-query head sharing.
//!
//! Implements the core attention kernel used by transformer LLMs:
//!
//! ```text
//! Attention(Q, K, V) = softmax(Q K^T / sqrt(d) + mask) V
//! ```
//!
//! Head layouts are described by [`AttentionConfig`]:
//! - multi-head attention (MHA): `num_kv_heads == num_q_heads`,
//! - multi-query attention (MQA): `num_kv_heads == 1`,
//! - grouped-query attention (GQA): every group of `num_q_heads / num_kv_heads`
//!   query heads shares one key/value head.
//!
//! Tensors are flat, row-major `f32` slices:
//! - queries: `[q_len, num_q_heads, head_dim]`
//! - keys / values: `[kv_len, num_kv_heads, head_dim]`
//! - output: `[q_len, num_q_heads, head_dim]`
//!
//! With causal masking, query row `i` sits at absolute position
//! `kv_len - q_len + i` (so decoding a single token against a KV cache
//! works naturally) and may attend only to key positions `<=` that position.
//! An optional sliding window further limits how far back a query may look.
//! The softmax uses the max-subtraction trick, so large logits never overflow.

use std::fmt;

/// Errors returned by attention routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttentionError {
    /// A head count or `head_dim` was zero.
    ZeroDimension,
    /// `num_q_heads` is not a multiple of `num_kv_heads`.
    IndivisibleHeads { num_q_heads: usize, num_kv_heads: usize },
    /// A tensor slice length did not match its expected shape.
    ShapeMismatch { name: &'static str, expected: usize, actual: usize },
    /// Causal attention needs `q_len <= kv_len`.
    QueryLongerThanKeys { q_len: usize, kv_len: usize },
    /// A sliding window of zero would mask every key.
    ZeroWindow,
}

impl fmt::Display for AttentionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => write!(f, "head counts and head_dim must be non-zero"),
            Self::IndivisibleHeads { num_q_heads, num_kv_heads } => write!(
                f,
                "num_q_heads ({num_q_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
            ),
            Self::ShapeMismatch { name, expected, actual } => {
                write!(f, "{name} has {actual} elements, expected {expected}")
            }
            Self::QueryLongerThanKeys { q_len, kv_len } => {
                write!(f, "causal attention needs q_len ({q_len}) <= kv_len ({kv_len})")
            }
            Self::ZeroWindow => write!(f, "sliding window must be at least 1"),
        }
    }
}

impl std::error::Error for AttentionError {}

/// Head layout and masking options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionConfig {
    /// Number of query heads.
    pub num_q_heads: usize,
    /// Number of key/value heads (must divide `num_q_heads`).
    pub num_kv_heads: usize,
    /// Features per head.
    pub head_dim: usize,
    /// Apply a causal (autoregressive) mask.
    pub causal: bool,
    /// Optional sliding window: a query at position `p` sees keys in
    /// `(p - window, p]`. Only meaningful together with `causal`.
    pub window: Option<usize>,
    /// Logit scale; `None` means `1 / sqrt(head_dim)`.
    pub scale: Option<f32>,
}

impl AttentionConfig {
    /// Standard multi-head attention config.
    pub fn mha(num_heads: usize, head_dim: usize) -> Self {
        Self::gqa(num_heads, num_heads, head_dim)
    }

    /// Grouped-query attention config (causal by default, no window).
    pub fn gqa(num_q_heads: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        Self { num_q_heads, num_kv_heads, head_dim, causal: true, window: None, scale: None }
    }

    /// Validates head counts and window.
    pub fn validate(&self) -> Result<(), AttentionError> {
        if self.num_q_heads == 0 || self.num_kv_heads == 0 || self.head_dim == 0 {
            return Err(AttentionError::ZeroDimension);
        }
        if !self.num_q_heads.is_multiple_of(self.num_kv_heads) {
            return Err(AttentionError::IndivisibleHeads {
                num_q_heads: self.num_q_heads,
                num_kv_heads: self.num_kv_heads,
            });
        }
        if self.window == Some(0) {
            return Err(AttentionError::ZeroWindow);
        }
        Ok(())
    }

    /// Number of query heads sharing each key/value head.
    pub fn group_size(&self) -> usize {
        self.num_q_heads / self.num_kv_heads
    }

    /// Key/value head used by query head `q_head`.
    pub fn kv_head_for(&self, q_head: usize) -> usize {
        q_head / self.group_size()
    }

    /// Effective logit scale.
    pub fn effective_scale(&self) -> f32 {
        self.scale.unwrap_or_else(|| 1.0 / (self.head_dim as f32).sqrt())
    }
}

/// In-place numerically stable softmax. Entries equal to `f32::NEG_INFINITY`
/// become exactly zero. If every entry is masked the slice is set to zeros.
pub fn softmax_in_place(xs: &mut [f32]) {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        xs.iter_mut().for_each(|x| *x = 0.0);
        return;
    }
    let mut sum = 0.0f32;
    for x in xs.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in xs.iter_mut() {
        *x /= sum;
    }
}

/// Returns whether query row `q_idx` may attend to key position `k_idx`.
pub fn is_visible(cfg: &AttentionConfig, q_len: usize, kv_len: usize, q_idx: usize, k_idx: usize) -> bool {
    if !cfg.causal {
        return true;
    }
    let pos = kv_len - q_len + q_idx;
    if k_idx > pos {
        return false;
    }
    match cfg.window {
        Some(w) => pos - k_idx < w,
        None => true,
    }
}

fn check_len(name: &'static str, expected: usize, actual: usize) -> Result<(), AttentionError> {
    if expected == actual {
        Ok(())
    } else {
        Err(AttentionError::ShapeMismatch { name, expected, actual })
    }
}

/// Output of [`attention_with_weights`].
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionOutput {
    /// `[q_len, num_q_heads, head_dim]`
    pub output: Vec<f32>,
    /// Attention probabilities, `[num_q_heads, q_len, kv_len]`.
    pub weights: Vec<f32>,
}

/// Computes attention and also returns the probability matrix per head.
pub fn attention_with_weights(
    cfg: &AttentionConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
) -> Result<AttentionOutput, AttentionError> {
    cfg.validate()?;
    let (hq, hkv, d) = (cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim);
    check_len("q", q_len * hq * d, q.len())?;
    check_len("k", kv_len * hkv * d, k.len())?;
    check_len("v", kv_len * hkv * d, v.len())?;
    if cfg.causal && q_len > kv_len {
        return Err(AttentionError::QueryLongerThanKeys { q_len, kv_len });
    }

    let scale = cfg.effective_scale();
    let mut output = vec![0.0f32; q_len * hq * d];
    let mut weights = vec![0.0f32; hq * q_len * kv_len];

    for h in 0..hq {
        let kvh = cfg.kv_head_for(h);
        for i in 0..q_len {
            let q_row = &q[(i * hq + h) * d..(i * hq + h + 1) * d];
            let row = &mut weights[(h * q_len + i) * kv_len..(h * q_len + i + 1) * kv_len];
            for (j, w) in row.iter_mut().enumerate() {
                *w = if is_visible(cfg, q_len, kv_len, i, j) {
                    let k_row = &k[(j * hkv + kvh) * d..(j * hkv + kvh + 1) * d];
                    q_row.iter().zip(k_row).map(|(a, b)| a * b).sum::<f32>() * scale
                } else {
                    f32::NEG_INFINITY
                };
            }
            softmax_in_place(row);
            let out = &mut output[(i * hq + h) * d..(i * hq + h + 1) * d];
            for (j, &p) in row.iter().enumerate() {
                if p == 0.0 {
                    continue;
                }
                let v_row = &v[(j * hkv + kvh) * d..(j * hkv + kvh + 1) * d];
                for (o, &x) in out.iter_mut().zip(v_row) {
                    *o += p * x;
                }
            }
        }
    }
    Ok(AttentionOutput { output, weights })
}

/// Computes attention output `[q_len, num_q_heads, head_dim]`.
pub fn attention(
    cfg: &AttentionConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
) -> Result<Vec<f32>, AttentionError> {
    attention_with_weights(cfg, q, k, v, q_len, kv_len).map(|o| o.output)
}

/// Expands GQA key/value heads to one head per query head
/// (`[len, num_kv_heads, d]` -> `[len, num_q_heads, d]`), the layout a
/// plain multi-head kernel would need.
pub fn repeat_kv(cfg: &AttentionConfig, kv: &[f32], len: usize) -> Result<Vec<f32>, AttentionError> {
    cfg.validate()?;
    let (hq, hkv, d) = (cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim);
    check_len("kv", len * hkv * d, kv.len())?;
    let mut out = Vec::with_capacity(len * hq * d);
    for t in 0..len {
        for h in 0..hq {
            let kvh = cfg.kv_head_for(h);
            out.extend_from_slice(&kv[(t * hkv + kvh) * d..(t * hkv + kvh + 1) * d]);
        }
    }
    Ok(out)
}

/// Bytes of KV cache per token for this layout (keys + values, `f32`).
pub fn kv_cache_bytes_per_token(cfg: &AttentionConfig) -> usize {
    2 * cfg.num_kv_heads * cfg.head_dim * std::mem::size_of::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    fn seq(n: usize, mul: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * mul).sin()).collect()
    }

    #[test]
    fn softmax_sums_to_one_and_is_stable() {
        let mut xs = vec![1000.0, 1001.0, 999.0];
        softmax_in_place(&mut xs);
        assert!(xs.iter().all(|x| x.is_finite()));
        assert!(approx(xs.iter().sum(), 1.0));
        assert!(xs[1] > xs[0] && xs[0] > xs[2]);
    }

    #[test]
    fn softmax_all_masked_gives_zeros() {
        let mut xs = vec![f32::NEG_INFINITY; 3];
        softmax_in_place(&mut xs);
        assert_eq!(xs, vec![0.0; 3]);
    }

    #[test]
    fn single_key_returns_its_value() {
        let cfg = AttentionConfig::mha(1, 2);
        let out = attention(&cfg, &[0.3, -0.7], &[1.0, 2.0], &[5.0, -4.0], 1, 1).unwrap();
        assert_eq!(out, vec![5.0, -4.0]);
    }

    #[test]
    fn equal_scores_average_values() {
        let mut cfg = AttentionConfig::mha(1, 2);
        cfg.causal = false;
        let q = [0.0, 0.0];
        let k = [1.0, 0.0, 0.0, 1.0];
        let v = [2.0, 0.0, 0.0, 4.0];
        let out = attention(&cfg, &q, &k, &v, 1, 2).unwrap();
        assert!(approx(out[0], 1.0) && approx(out[1], 2.0));
    }

    #[test]
    fn causal_mask_blocks_future_keys() {
        let cfg = AttentionConfig::mha(1, 2);
        let (q, k, v) = (seq(6, 0.5), seq(6, 0.9), seq(6, 1.3));
        let res = attention_with_weights(&cfg, &q, &k, &v, 3, 3).unwrap();
        let w = &res.weights;
        assert!(approx(w[0], 1.0));
        assert_eq!(w[1], 0.0);
        assert_eq!(w[2], 0.0);
        assert_eq!(w[5], 0.0);
        for row in w.chunks(3) {
            assert!(approx(row.iter().sum(), 1.0));
        }
        // First query sees only the first key, so it copies the first value.
        assert!(approx(res.output[0], v[0]) && approx(res.output[1], v[1]));
    }

    #[test]
    fn decode_step_matches_last_row_of_prefill() {
        let cfg = AttentionConfig::gqa(4, 2, 3);
        let len = 5;
        let q = seq(len * 4 * 3, 0.37);
        let k = seq(len * 2 * 3, 0.71);
        let v = seq(len * 2 * 3, 1.11);
        let full = attention(&cfg, &q, &k, &v, len, len).unwrap();
        let last_q = &q[(len - 1) * 12..];
        let step = attention(&cfg, last_q, &k, &v, 1, len).unwrap();
        for (a, b) in step.iter().zip(&full[(len - 1) * 12..]) {
            assert!(approx(*a, *b));
        }
    }

    #[test]
    fn gqa_equals_mha_with_repeated_kv() {
        let gqa = AttentionConfig::gqa(6, 2, 4);
        let mha = AttentionConfig::mha(6, 4);
        let len = 4;
        let q = seq(len * 6 * 4, 0.23);
        let k = seq(len * 2 * 4, 0.61);
        let v = seq(len * 2 * 4, 0.97);
        let a = attention(&gqa, &q, &k, &v, len, len).unwrap();
        let kr = repeat_kv(&gqa, &k, len).unwrap();
        let vr = repeat_kv(&gqa, &v, len).unwrap();
        let b = attention(&mha, &q, &kr, &vr, len, len).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!(approx(*x, *y));
        }
    }

    #[test]
    fn mqa_heads_share_single_kv_head() {
        let cfg = AttentionConfig::gqa(3, 1, 2);
        assert_eq!(cfg.group_size(), 3);
        assert_eq!((0..3).map(|h| cfg.kv_head_for(h)).collect::<Vec<_>>(), vec![0, 0, 0]);
        // Identical queries per head => identical outputs per head.
        let q = [0.5, -0.2, 0.5, -0.2, 0.5, -0.2];
        let out = attention(&cfg, &q, &[1.0, 0.0], &[3.0, 7.0], 1, 1).unwrap();
        assert_eq!(out, vec![3.0, 7.0, 3.0, 7.0, 3.0, 7.0]);
    }

    #[test]
    fn sliding_window_limits_lookback() {
        let mut cfg = AttentionConfig::mha(1, 1);
        cfg.window = Some(2);
        assert!(is_visible(&cfg, 4, 4, 3, 3));
        assert!(is_visible(&cfg, 4, 4, 3, 2));
        assert!(!is_visible(&cfg, 4, 4, 3, 1));
        let res = attention_with_weights(&cfg, &[1.0; 4], &[1.0; 4], &[0.0, 0.0, 2.0, 4.0], 4, 4).unwrap();
        let last = &res.weights[12..16];
        assert_eq!(&last[..2], &[0.0, 0.0]);
        assert!(approx(res.output[3], 3.0));
    }

    #[test]
    fn custom_scale_sharpens_distribution() {
        let mut cfg = AttentionConfig::mha(1, 1);
        cfg.causal = false;
        let soft = attention_with_weights(&cfg, &[1.0], &[1.0, 0.0], &[1.0, 0.0], 1, 2).unwrap();
        cfg.scale = Some(50.0);
        let sharp = attention_with_weights(&cfg, &[1.0], &[1.0, 0.0], &[1.0, 0.0], 1, 2).unwrap();
        assert!(sharp.weights[0] > soft.weights[0]);
        assert!(sharp.weights[0] > 0.999);
    }

    #[test]
    fn rejects_bad_configs_and_shapes() {
        assert_eq!(AttentionConfig::gqa(0, 1, 4).validate(), Err(AttentionError::ZeroDimension));
        assert_eq!(
            AttentionConfig::gqa(6, 4, 4).validate(),
            Err(AttentionError::IndivisibleHeads { num_q_heads: 6, num_kv_heads: 4 })
        );
        let mut w = AttentionConfig::mha(1, 1);
        w.window = Some(0);
        assert_eq!(w.validate(), Err(AttentionError::ZeroWindow));
        let cfg = AttentionConfig::mha(1, 2);
        assert_eq!(
            attention(&cfg, &[1.0], &[1.0, 2.0], &[1.0, 2.0], 1, 1),
            Err(AttentionError::ShapeMismatch { name: "q", expected: 2, actual: 1 })
        );
        assert_eq!(
            attention(&cfg, &[0.0; 4], &[0.0; 2], &[0.0; 2], 2, 1),
            Err(AttentionError::QueryLongerThanKeys { q_len: 2, kv_len: 1 })
        );
    }

    #[test]
    fn kv_cache_savings_from_gqa() {
        let mha = AttentionConfig::mha(32, 128);
        let gqa = AttentionConfig::gqa(32, 8, 128);
        assert_eq!(kv_cache_bytes_per_token(&mha), 32_768);
        assert_eq!(kv_cache_bytes_per_token(&mha) / kv_cache_bytes_per_token(&gqa), 4);
    }

    #[test]
    fn error_messages_are_readable() {
        let e = AttentionError::IndivisibleHeads { num_q_heads: 6, num_kv_heads: 4 };
        assert!(e.to_string().contains("multiple"));
    }
}
