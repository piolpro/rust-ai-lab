//! Rotary position embeddings (RoPE).
//!
//! RoPE encodes absolute positions by rotating pairs of features in each
//! query/key vector by an angle proportional to the position. The dot product
//! of a rotated query at position `m` and a rotated key at position `n`
//! depends only on the relative offset `m - n`.
//!
//! Two pair layouts are supported:
//! - [`Pairing::Interleaved`]: pairs `(x[2i], x[2i + 1])` (original RoFormer).
//! - [`Pairing::HalfSplit`]: pairs `(x[i], x[i + dim / 2])` (GPT-NeoX / LLaMA).

use std::f32::consts::PI;
use std::fmt;

/// How feature pairs are laid out inside a head vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pairing {
    /// Adjacent features form a pair: `(x[2i], x[2i + 1])`.
    Interleaved,
    /// Features `dim / 2` apart form a pair: `(x[i], x[i + dim / 2])`.
    HalfSplit,
}

/// Errors returned when constructing or applying RoPE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RopeError {
    /// The head dimension must be non-zero and even.
    InvalidDim(usize),
    /// The frequency base must be finite and positive.
    InvalidBase,
    /// A vector (or buffer) length is not a multiple of the head dimension.
    LengthMismatch {
        /// Expected multiple.
        head_dim: usize,
        /// Actual length.
        len: usize,
    },
    /// A sequence position exceeds the range of `usize`.
    PositionOverflow,
    /// The buffer length does not match `seq_len * num_heads * head_dim`.
    BufferShape {
        /// Expected length.
        expected: usize,
        /// Actual length.
        len: usize,
    },
}

impl fmt::Display for RopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RopeError::InvalidDim(d) => write!(f, "head dim must be non-zero and even, got {d}"),
            RopeError::InvalidBase => write!(f, "RoPE base must be finite and positive"),
            RopeError::LengthMismatch { head_dim, len } => {
                write!(f, "length {len} is not a multiple of head dim {head_dim}")
            }
            RopeError::PositionOverflow => write!(f, "sequence position overflows usize"),
            RopeError::BufferShape { expected, len } => {
                write!(f, "buffer length {len} does not match expected {expected}")
            }
        }
    }
}

impl std::error::Error for RopeError {}

/// Precomputed rotary position embedding configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    dim: usize,
    base: f32,
    pairing: Pairing,
    /// `inv_freq[i] = base^(-2i / dim)`, optionally divided by a linear scale.
    inv_freq: Vec<f32>,
}

impl Rope {
    /// Creates a RoPE configuration with the default base of 10 000.
    pub fn new(dim: usize, pairing: Pairing) -> Result<Self, RopeError> {
        Self::with_base(dim, 10_000.0, pairing)
    }

    /// Creates a RoPE configuration with a custom frequency `base`.
    pub fn with_base(dim: usize, base: f32, pairing: Pairing) -> Result<Self, RopeError> {
        if dim == 0 || dim % 2 != 0 {
            return Err(RopeError::InvalidDim(dim));
        }
        if !base.is_finite() || base <= 0.0 {
            return Err(RopeError::InvalidBase);
        }
        let half = dim / 2;
        let inv_freq = (0..half)
            .map(|i| base.powf(-2.0 * i as f32 / dim as f32))
            .collect();
        Ok(Self {
            dim,
            base,
            pairing,
            inv_freq,
        })
    }

    /// Returns a copy whose frequencies are divided by `scale` (linear
    /// position interpolation, as used to extend context length).
    ///
    /// `scale` must be finite and positive; `1.0` leaves the frequencies unchanged.
    pub fn with_linear_scaling(&self, scale: f32) -> Result<Self, RopeError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(RopeError::InvalidBase);
        }
        let mut out = self.clone();
        for f in &mut out.inv_freq {
            *f /= scale;
        }
        Ok(out)
    }

    /// Head dimension this configuration was built for.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Frequency base.
    pub fn base(&self) -> f32 {
        self.base
    }

    /// Pair layout.
    pub fn pairing(&self) -> Pairing {
        self.pairing
    }

    /// Inverse frequencies, one per rotated pair.
    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    /// Rotation angle of pair `i` at `position`.
    pub fn angle(&self, position: usize, i: usize) -> f32 {
        position as f32 * self.inv_freq[i]
    }

    /// Applies the rotation for `position` in place to one head vector of length `dim`.
    pub fn apply(&self, x: &mut [f32], position: usize) -> Result<(), RopeError> {
        self.rotate(x, position, 1.0)
    }

    /// Applies the inverse rotation (negated angles), undoing [`Rope::apply`].
    pub fn apply_inverse(&self, x: &mut [f32], position: usize) -> Result<(), RopeError> {
        self.rotate(x, position, -1.0)
    }

    fn rotate(&self, x: &mut [f32], position: usize, sign: f32) -> Result<(), RopeError> {
        if x.len() != self.dim {
            return Err(RopeError::LengthMismatch {
                head_dim: self.dim,
                len: x.len(),
            });
        }
        let half = self.dim / 2;
        for i in 0..half {
            let theta = sign * self.angle(position, i);
            let (s, c) = theta.sin_cos();
            let (a, b) = match self.pairing {
                Pairing::Interleaved => (2 * i, 2 * i + 1),
                Pairing::HalfSplit => (i, i + half),
            };
            let (x0, x1) = (x[a], x[b]);
            x[a] = x0 * c - x1 * s;
            x[b] = x0 * s + x1 * c;
        }
        Ok(())
    }

    /// Validates that every position in a sequence is representable before mutating data.
    fn check_positions(count: usize, start_pos: usize) -> Result<(), RopeError> {
        if count > 0 && start_pos.checked_add(count - 1).is_none() {
            return Err(RopeError::PositionOverflow);
        }
        Ok(())
    }

    /// Applies RoPE to a flat buffer of consecutive head vectors, where vector
    /// `t` is rotated by position `start_pos + t`.
    pub fn apply_sequence(&self, x: &mut [f32], start_pos: usize) -> Result<(), RopeError> {
        if !x.len().is_multiple_of(self.dim) {
            return Err(RopeError::LengthMismatch {
                head_dim: self.dim,
                len: x.len(),
            });
        }
        Self::check_positions(x.len() / self.dim, start_pos)?;
        for (t, chunk) in x.chunks_exact_mut(self.dim).enumerate() {
            self.rotate(chunk, start_pos + t, 1.0)?;
        }
        Ok(())
    }

    /// Applies RoPE to a row-major `[seq_len, num_heads, head_dim]` buffer.
    /// Every head of token `t` is rotated by position `start_pos + t`.
    pub fn apply_heads(
        &self,
        x: &mut [f32],
        seq_len: usize,
        num_heads: usize,
        start_pos: usize,
    ) -> Result<(), RopeError> {
        let expected = seq_len
            .checked_mul(num_heads)
            .and_then(|v| v.checked_mul(self.dim))
            .ok_or(RopeError::BufferShape {
                expected: usize::MAX,
                len: x.len(),
            })?;
        if x.len() != expected {
            return Err(RopeError::BufferShape {
                expected,
                len: x.len(),
            });
        }
        if num_heads > 0 {
            Self::check_positions(seq_len, start_pos)?;
        }
        for t in 0..seq_len {
            for h in 0..num_heads {
                let start = (t * num_heads + h) * self.dim;
                self.rotate(&mut x[start..start + self.dim], start_pos + t, 1.0)?;
            }
        }
        Ok(())
    }
}

/// Dot product of two equal-length slices.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Wraps an angle into `(-PI, PI]` (helper for inspecting relative angles).
pub fn wrap_angle(theta: f32) -> f32 {
    let mut t = theta % (2.0 * PI);
    if t > PI {
        t -= 2.0 * PI;
    } else if t <= -PI {
        t += 2.0 * PI;
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn norm(x: &[f32]) -> f32 {
        dot(x, x).sqrt()
    }

    #[test]
    fn rejects_invalid_config() {
        assert_eq!(Rope::new(0, Pairing::Interleaved).unwrap_err(), RopeError::InvalidDim(0));
        assert_eq!(Rope::new(7, Pairing::HalfSplit).unwrap_err(), RopeError::InvalidDim(7));
        assert_eq!(
            Rope::with_base(8, 0.0, Pairing::Interleaved).unwrap_err(),
            RopeError::InvalidBase
        );
        assert_eq!(
            Rope::with_base(8, f32::NAN, Pairing::Interleaved).unwrap_err(),
            RopeError::InvalidBase
        );
    }

    #[test]
    fn inverse_frequencies_match_formula() {
        let r = Rope::with_base(8, 10_000.0, Pairing::Interleaved).unwrap();
        assert_eq!(r.inv_freq().len(), 4);
        assert!((r.inv_freq()[0] - 1.0).abs() < 1e-6);
        for i in 0..4 {
            let expected = 10_000f32.powf(-2.0 * i as f32 / 8.0);
            assert!((r.inv_freq()[i] - expected).abs() < 1e-6);
        }
        assert_eq!(r.dim(), 8);
        assert_eq!(r.base(), 10_000.0);
        assert_eq!(r.pairing(), Pairing::Interleaved);
    }

    #[test]
    fn position_zero_is_identity() {
        for pairing in [Pairing::Interleaved, Pairing::HalfSplit] {
            let r = Rope::new(16, pairing).unwrap();
            let x = sample(16, 1);
            let mut y = x.clone();
            r.apply(&mut y, 0).unwrap();
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn rotation_preserves_norm() {
        for pairing in [Pairing::Interleaved, Pairing::HalfSplit] {
            let r = Rope::new(32, pairing).unwrap();
            let x = sample(32, 7);
            for pos in [1, 5, 100, 4096] {
                let mut y = x.clone();
                r.apply(&mut y, pos).unwrap();
                assert!((norm(&x) - norm(&y)).abs() < 1e-4, "pos {pos}");
            }
        }
    }

    #[test]
    fn inverse_undoes_rotation() {
        for pairing in [Pairing::Interleaved, Pairing::HalfSplit] {
            let r = Rope::new(16, pairing).unwrap();
            let x = sample(16, 3);
            let mut y = x.clone();
            r.apply(&mut y, 42).unwrap();
            assert!(y.iter().zip(&x).any(|(a, b)| (a - b).abs() > 1e-3));
            r.apply_inverse(&mut y, 42).unwrap();
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn known_values_interleaved_position_one() {
        // dim 2, pair 0 has inv_freq 1, so position 1 rotates by 1 radian.
        let r = Rope::new(2, Pairing::Interleaved).unwrap();
        let mut x = vec![1.0f32, 0.0];
        r.apply(&mut x, 1).unwrap();
        assert!((x[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((x[1] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn known_values_half_split() {
        let r = Rope::new(4, Pairing::HalfSplit).unwrap();
        let mut x = vec![1.0f32, 1.0, 0.0, 0.0];
        r.apply(&mut x, 1).unwrap();
        let theta1 = 10_000f32.powf(-0.5);
        assert!((x[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((x[2] - 1.0f32.sin()).abs() < 1e-6);
        assert!((x[1] - theta1.cos()).abs() < 1e-6);
        assert!((x[3] - theta1.sin()).abs() < 1e-6);
    }

    #[test]
    fn dot_product_depends_only_on_relative_position() {
        for pairing in [Pairing::Interleaved, Pairing::HalfSplit] {
            let r = Rope::new(16, pairing).unwrap();
            let q = sample(16, 11);
            let k = sample(16, 12);
            let score = |m: usize, n: usize| {
                let mut qm = q.clone();
                let mut kn = k.clone();
                r.apply(&mut qm, m).unwrap();
                r.apply(&mut kn, n).unwrap();
                dot(&qm, &kn)
            };
            let reference = score(3, 1); // offset 2
            for (m, n) in [(2, 0), (10, 8), (102, 100), (1000, 998)] {
                assert!((score(m, n) - reference).abs() < 1e-4, "{pairing:?} ({m},{n})");
            }
            // A different offset generally gives a different score.
            assert!((score(5, 1) - reference).abs() > 1e-3);
        }
    }

    #[test]
    fn sequence_matches_per_vector_application() {
        let r = Rope::new(8, Pairing::HalfSplit).unwrap();
        let x = sample(8 * 5, 21);
        let mut seq = x.clone();
        r.apply_sequence(&mut seq, 10).unwrap();
        for t in 0..5 {
            let mut v = x[t * 8..(t + 1) * 8].to_vec();
            r.apply(&mut v, 10 + t).unwrap();
            assert_eq!(&seq[t * 8..(t + 1) * 8], &v[..]);
        }
    }

    #[test]
    fn heads_share_token_position() {
        let r = Rope::new(4, Pairing::Interleaved).unwrap();
        let (seq_len, heads) = (3, 2);
        let x = sample(seq_len * heads * 4, 5);
        let mut buf = x.clone();
        r.apply_heads(&mut buf, seq_len, heads, 0).unwrap();
        for t in 0..seq_len {
            for h in 0..heads {
                let s = (t * heads + h) * 4;
                let mut v = x[s..s + 4].to_vec();
                r.apply(&mut v, t).unwrap();
                assert_eq!(&buf[s..s + 4], &v[..]);
            }
        }
        assert_eq!(
            r.apply_heads(&mut buf, 2, heads, 0).unwrap_err(),
            RopeError::BufferShape { expected: 16, len: 24 }
        );
    }

    #[test]
    fn rejects_length_mismatch() {
        let r = Rope::new(8, Pairing::Interleaved).unwrap();
        assert_eq!(
            r.apply(&mut [0.0; 6], 1).unwrap_err(),
            RopeError::LengthMismatch { head_dim: 8, len: 6 }
        );
        assert!(r.apply_sequence(&mut [0.0; 12], 0).is_err());
        assert!(r.apply_sequence(&mut [], 0).is_ok());
    }

    #[test]
    fn linear_scaling_divides_angles() {
        let r = Rope::new(8, Pairing::HalfSplit).unwrap();
        let s = r.with_linear_scaling(4.0).unwrap();
        for i in 0..4 {
            assert!((s.angle(8, i) - r.angle(2, i)).abs() < 1e-6);
        }
        assert!(r.with_linear_scaling(0.0).is_err());
        assert!(r.with_linear_scaling(-1.0).is_err());
    }

    #[test]
    fn wrap_angle_maps_into_range() {
        assert!((wrap_angle(3.0 * PI) + PI).abs() < 1e-5 || (wrap_angle(3.0 * PI) - PI).abs() < 1e-5);
        assert!((wrap_angle(0.5) - 0.5).abs() < 1e-6);
        assert!((wrap_angle(-0.5) + 0.5).abs() < 1e-6);
        let w = wrap_angle(10.0);
        assert!(w > -PI && w <= PI);
    }
    #[test]
    fn position_overflow_is_rejected_without_changing_input() {
        let r = Rope::new(2, Pairing::Interleaved).unwrap();
        let original = vec![1.0, 0.0, 0.5, 0.5];
        let mut x = original.clone();
        assert_eq!(
            r.apply_sequence(&mut x, usize::MAX),
            Err(RopeError::PositionOverflow)
        );
        assert_eq!(x, original);
        assert_eq!(
            r.apply_heads(&mut x, 2, 1, usize::MAX),
            Err(RopeError::PositionOverflow)
        );
        assert_eq!(x, original);
        assert!(r.apply_sequence(&mut x, usize::MAX - 1).is_ok());
        assert!(r.apply_sequence(&mut original.clone()[..2], usize::MAX).is_ok());
        assert!(r.apply_sequence(&mut [], usize::MAX).is_ok());
        assert!(r.apply_heads(&mut [], 2, 0, usize::MAX).is_ok());
    }
}
