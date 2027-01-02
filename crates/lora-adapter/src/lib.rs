//! Low-rank adaptation (LoRA) for dense linear layers.
//!
//! A layer computes `y = W x + bias + scale * B (A x)`, where `A` has shape
//! `[rank, in_features]`, `B` has shape `[out_features, rank]`, and
//! `scale = alpha / rank` (or `alpha / sqrt(rank)` for rank-stabilized LoRA).
//! The base weights are frozen. `B` starts at zero, so a new adapter preserves
//! the base layer's output.

use std::fmt;

/// Errors returned by LoRA operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A dimension is invalid or the resulting size overflows.
    InvalidDimension(&'static str),
    /// Alpha is not finite.
    InvalidAlpha,
    /// The learning rate is negative or non-finite.
    InvalidLearningRate,
    /// A buffer has an unexpected length.
    ShapeMismatch {
        /// Name of the buffer.
        name: &'static str,
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },
    /// An input contains NaN or infinity.
    NonFiniteInput(&'static str),
    /// An arithmetic result is not finite.
    NumericalOverflow,
    /// The requested operation is incompatible with the current merged state.
    InvalidState(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension(s) => write!(f, "invalid dimension: {s}"),
            Self::InvalidAlpha => write!(f, "alpha must be finite"),
            Self::InvalidLearningRate => write!(f, "learning rate must be finite and non-negative"),
            Self::ShapeMismatch { name, expected, actual } => {
                write!(f, "{name}: expected {expected} elements, got {actual}")
            }
            Self::NonFiniteInput(s) => write!(f, "{s} contains a non-finite value"),
            Self::NumericalOverflow => write!(f, "LoRA computation produced a non-finite result"),
            Self::InvalidState(s) => write!(f, "invalid adapter state: {s}"),
        }
    }
}

impl std::error::Error for Error {}

fn size(a: usize, b: usize) -> Result<usize, Error> {
    if a == 0 || b == 0 {
        return Err(Error::InvalidDimension("dimensions must be non-zero"));
    }
    a.checked_mul(b)
        .ok_or(Error::InvalidDimension("matrix size overflows"))
}

fn check_finite(v: &[f32], name: &'static str) -> Result<(), Error> {
    if v.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFiniteInput(name));
    }
    Ok(())
}

fn validate(v: &[f32], expected: usize, name: &'static str) -> Result<(), Error> {
    if v.len() != expected {
        return Err(Error::ShapeMismatch { name, expected, actual: v.len() });
    }
    check_finite(v, name)
}

fn narrow(v: f64) -> Result<f32, Error> {
    let x = v as f32;
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::NumericalOverflow)
    }
}

fn narrow_vec(v: Vec<f64>) -> Result<Vec<f32>, Error> {
    v.into_iter().map(narrow).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

/// Scaling convention for the low-rank branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scaling {
    /// Standard LoRA: `alpha / rank`.
    Standard,
    /// Rank-stabilized LoRA: `alpha / sqrt(rank)`.
    RankStabilized,
}

/// Gradients of the trainable adapter and its input.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraGradients {
    /// Gradient with respect to the input, `[rows, in_features]`.
    pub input: Vec<f32>,
    /// Gradient with respect to `A`, `[rank, in_features]`.
    pub a: Vec<f32>,
    /// Gradient with respect to `B`, `[out_features, rank]`.
    pub b: Vec<f32>,
}

/// A frozen linear layer with a trainable low-rank adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraLinear {
    in_features: usize,
    out_features: usize,
    rank: usize,
    alpha: f32,
    scaling: Scaling,
    base: Vec<f32>,
    bias: Option<Vec<f32>>,
    a: Vec<f32>,
    b: Vec<f32>,
    merged: Option<Vec<f32>>,
}

impl LoraLinear {
    /// Wraps row-major base weights `[out_features, in_features]`.
    ///
    /// `A` is initialized uniformly in `[-1/sqrt(in_features), 1/sqrt(in_features))`
    /// from `seed`; `B` is initialized to zero.
    pub fn new(
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f32,
        base: Vec<f32>,
        seed: u64,
    ) -> Result<Self, Error> {
        validate(&base, size(out_features, in_features)?, "base weights")?;
        let ac = size(rank, in_features)?;
        let bc = size(out_features, rank)?;
        if !alpha.is_finite() {
            return Err(Error::InvalidAlpha);
        }
        let mut state = seed;
        let bound = 1.0 / (in_features as f32).sqrt();
        let a = (0..ac)
            .map(|_| {
                state = state.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^= z >> 31;
                let u = (z >> 40) as f32 / (1u32 << 24) as f32;
                (2.0 * u - 1.0) * bound
            })
            .collect();
        Ok(Self {
            in_features,
            out_features,
            rank,
            alpha,
            scaling: Scaling::Standard,
            base,
            bias: None,
            a,
            b: vec![0.0; bc],
            merged: None,
        })
    }

    /// Sets an output bias on this layer.
    pub fn with_bias(mut self, bias: Vec<f32>) -> Result<Self, Error> {
        validate(&bias, self.out_features, "bias")?;
        self.bias = Some(bias);
        Ok(self)
    }

    fn require_unmerged(&self) -> Result<(), Error> {
        if self.is_merged() {
            Err(Error::InvalidState("unmerge the adapter before changing or training it"))
        } else {
            Ok(())
        }
    }

    /// Changes the scaling convention.
    pub fn set_scaling(&mut self, scaling: Scaling) -> Result<(), Error> {
        self.require_unmerged()?;
        self.scaling = scaling;
        Ok(())
    }

    /// Replaces both adapter matrices, for example when loading saved adapter weights.
    pub fn set_adapter(&mut self, a: Vec<f32>, b: Vec<f32>) -> Result<(), Error> {
        self.require_unmerged()?;
        validate(&a, self.a.len(), "adapter A")?;
        validate(&b, self.b.len(), "adapter B")?;
        self.a = a;
        self.b = b;
        Ok(())
    }

    /// Adapter down-projection, `[rank, in_features]`.
    pub fn a(&self) -> &[f32] {
        &self.a
    }

    /// Adapter up-projection, `[out_features, rank]`.
    pub fn b(&self) -> &[f32] {
        &self.b
    }

    /// Input dimension.
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Output dimension.
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Adapter rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Whether the adapter is currently folded into a cached dense matrix.
    pub fn is_merged(&self) -> bool {
        self.merged.is_some()
    }

    /// Multiplier applied to the low-rank branch.
    pub fn scale(&self) -> f32 {
        match self.scaling {
            Scaling::Standard => self.alpha / self.rank as f32,
            Scaling::RankStabilized => self.alpha / (self.rank as f32).sqrt(),
        }
    }

    /// Number of trainable parameters (all parameters of A and B).
    pub fn trainable_params(&self) -> usize {
        self.a.len() + self.b.len()
    }

    /// Number of frozen parameters (base weights and optional bias).
    pub fn frozen_params(&self) -> usize {
        self.base.len() + self.bias.as_ref().map_or(0, Vec::len)
    }

    fn scaled_delta(&self, o: usize, i: usize) -> f64 {
        let mut sum = 0.0;
        for r in 0..self.rank {
            sum += f64::from(self.b[o * self.rank + r])
                * f64::from(self.a[r * self.in_features + i]);
        }
        sum * f64::from(self.scale())
    }

    /// Materializes the scaled low-rank update `scale * B A`.
    pub fn delta_weights(&self) -> Result<Vec<f32>, Error> {
        let mut out = Vec::with_capacity(self.base.len());
        for o in 0..self.out_features {
            for i in 0..self.in_features {
                out.push(narrow(self.scaled_delta(o, i))?);
            }
        }
        Ok(out)
    }

    /// Returns base weights plus the low-rank update without changing the layer.
    pub fn effective_weights(&self) -> Result<Vec<f32>, Error> {
        if let Some(w) = &self.merged {
            return Ok(w.clone());
        }
        let mut out = Vec::with_capacity(self.base.len());
        for o in 0..self.out_features {
            for i in 0..self.in_features {
                let k = o * self.in_features + i;
                out.push(narrow(f64::from(self.base[k]) + self.scaled_delta(o, i))?);
            }
        }
        Ok(out)
    }

    /// Caches the combined dense weights for inference. Merging twice is a no-op.
    pub fn merge(&mut self) -> Result<(), Error> {
        if !self.is_merged() {
            self.merged = Some(self.effective_weights()?);
        }
        Ok(())
    }

    /// Discards the merged cache, restoring exact unmerged computation.
    pub fn unmerge(&mut self) {
        self.merged = None;
    }

    fn check_input(&self, x: &[f32]) -> Result<usize, Error> {
        if !x.len().is_multiple_of(self.in_features) {
            let rows = x.len() / self.in_features;
            return Err(Error::ShapeMismatch {
                name: "input",
                expected: rows * self.in_features,
                actual: x.len(),
            });
        }
        check_finite(x, "input")?;
        Ok(x.len() / self.in_features)
    }

    fn low_rank(&self, row: &[f32]) -> Vec<f64> {
        self.a.chunks_exact(self.in_features).map(|a| dot(a, row)).collect()
    }

    /// Runs a row-major batch `[rows, in_features]`.
    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>, Error> {
        let rows = self.check_input(x)?;
        let capacity = rows
            .checked_mul(self.out_features)
            .ok_or(Error::InvalidDimension("output size overflows"))?;
        let mut out = Vec::with_capacity(capacity);
        for row in x.chunks_exact(self.in_features) {
            let z = if self.merged.is_none() { self.low_rank(row) } else { Vec::new() };
            for o in 0..self.out_features {
                let range = o * self.in_features..(o + 1) * self.in_features;
                let mut y = match &self.merged {
                    Some(w) => dot(&w[range], row),
                    None => {
                        let delta: f64 = self.b[o * self.rank..(o + 1) * self.rank]
                            .iter()
                            .zip(&z)
                            .map(|(&b, &zr)| f64::from(b) * zr)
                            .sum();
                        dot(&self.base[range], row) + f64::from(self.scale()) * delta
                    }
                };
                if let Some(b) = &self.bias {
                    y += f64::from(b[o]);
                }
                out.push(narrow(y)?);
            }
        }
        Ok(out)
    }

    /// Computes gradients for the input and adapter matrices.
    /// The layer must be unmerged.
    pub fn backward(&self, x: &[f32], grad_out: &[f32]) -> Result<LoraGradients, Error> {
        self.require_unmerged()?;
        let rows = self.check_input(x)?;
        let expected = rows
            .checked_mul(self.out_features)
            .ok_or(Error::InvalidDimension("output size overflows"))?;
        validate(grad_out, expected, "output gradient")?;
        let (n, m, k) = (self.in_features, self.out_features, self.rank);
        let scale = f64::from(self.scale());
        let mut dx = vec![0.0; x.len()];
        let mut da = vec![0.0; self.a.len()];
        let mut db = vec![0.0; self.b.len()];
        for (t, (row, go)) in x.chunks_exact(n).zip(grad_out.chunks_exact(m)).enumerate() {
            let z = self.low_rank(row);
            for i in 0..n {
                let mut base_grad = 0.0;
                for o in 0..m {
                    base_grad += f64::from(go[o]) * f64::from(self.base[o * n + i]);
                }
                dx[t * n + i] = base_grad;
            }
            for r in 0..k {
                let mut dz = 0.0;
                for o in 0..m {
                    dz += f64::from(go[o]) * f64::from(self.b[o * k + r]);
                    db[o * k + r] += scale * f64::from(go[o]) * z[r];
                }
                dz *= scale;
                for i in 0..n {
                    da[r * n + i] += dz * f64::from(row[i]);
                    dx[t * n + i] += dz * f64::from(self.a[r * n + i]);
                }
            }
        }
        Ok(LoraGradients {
            input: narrow_vec(dx)?,
            a: narrow_vec(da)?,
            b: narrow_vec(db)?,
        })
    }

    /// Applies a plain gradient-descent update to A and B atomically.
    ///
    /// Either both matrices are updated or the layer is left unchanged.
    pub fn update_adapter(&mut self, grad_a: &[f32], grad_b: &[f32], lr: f32) -> Result<(), Error> {
        self.require_unmerged()?;
        validate(grad_a, self.a.len(), "gradient A")?;
        validate(grad_b, self.b.len(), "gradient B")?;
        if !lr.is_finite() || lr < 0.0 {
            return Err(Error::InvalidLearningRate);
        }
        let apply = |p: &[f32], g: &[f32]| -> Result<Vec<f32>, Error> {
            p.iter()
                .zip(g)
                .map(|(&w, &d)| narrow(f64::from(w) - f64::from(lr) * f64::from(d)))
                .collect()
        };
        let a = apply(&self.a, grad_a)?;
        let b = apply(&self.b, grad_b)?;
        self.a = a;
        self.b = b;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Vec<f32> {
        vec![0.2, -0.4, 0.6, 0.1, 0.3, -0.5]
    }

    fn layer() -> LoraLinear {
        let mut l = LoraLinear::new(3, 2, 2, 4.0, base(), 7)
            .unwrap()
            .with_bias(vec![0.1, -0.2])
            .unwrap();
        l.set_adapter(
            vec![0.5, -0.2, 0.3, -0.1, 0.7, 0.4],
            vec![0.6, -0.3, 0.2, 0.8],
        )
        .unwrap();
        l
    }

    fn close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= tol, "index {i}: {x} != {y}");
        }
    }

    #[test]
    fn initialization_preserves_base_and_is_deterministic() {
        let l = LoraLinear::new(3, 2, 2, 4.0, base(), 11).unwrap();
        let same = LoraLinear::new(3, 2, 2, 4.0, base(), 11).unwrap();
        let other = LoraLinear::new(3, 2, 2, 4.0, base(), 12).unwrap();
        assert_eq!(l, same);
        assert_ne!(l.a(), other.a());
        assert_eq!(l.b(), &[0.0; 4]);
        let bound = 1.0 / 3.0f32.sqrt();
        assert!(l.a().iter().all(|v| v.abs() <= bound));
        close(&l.forward(&[1.0, 2.0, -1.0]).unwrap(), &[-1.2, 1.2], 1e-6);
        assert_eq!(l.trainable_params(), 10);
        assert_eq!(l.frozen_params(), 6);
    }

    #[test]
    fn forward_matches_materialized_weights() {
        let l = layer();
        let x = [1.0, -2.0, 0.5, -0.3, 0.8, 1.2];
        let w = l.effective_weights().unwrap();
        let y = l.forward(&x).unwrap();
        for t in 0..2 {
            for o in 0..2 {
                let bias = [0.1, -0.2][o];
                let expected = dot(&w[o * 3..o * 3 + 3], &x[t * 3..t * 3 + 3]) as f32 + bias;
                assert!((y[t * 2 + o] - expected).abs() < 1e-5);
            }
        }
        let delta = l.delta_weights().unwrap();
        for i in 0..6 {
            assert!((w[i] - base()[i] - delta[i]).abs() < 1e-6);
        }
        assert_eq!((l.in_features(), l.out_features(), l.rank()), (3, 2, 2));
    }

    #[test]
    fn rank_one_known_delta() {
        let mut l = LoraLinear::new(2, 2, 1, 3.0, vec![0.0; 4], 0).unwrap();
        l.set_adapter(vec![1.0, -2.0], vec![2.0, 0.5]).unwrap();
        assert_eq!(l.delta_weights().unwrap(), vec![6.0, -12.0, 1.5, -3.0]);
        assert_eq!(l.forward(&[1.0, 1.0]).unwrap(), vec![-6.0, -1.5]);
    }

    #[test]
    fn scaling_modes() {
        let mut l = LoraLinear::new(2, 1, 4, 8.0, vec![0.0; 2], 0).unwrap();
        assert_eq!(l.scale(), 2.0);
        l.set_scaling(Scaling::RankStabilized).unwrap();
        assert_eq!(l.scale(), 4.0);
        let zero = LoraLinear::new(2, 1, 1, 0.0, vec![1.0, 2.0], 0).unwrap();
        assert_eq!(zero.effective_weights().unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn merge_is_idempotent_and_reversible() {
        let mut l = layer();
        let original = l.clone();
        let x = [0.7, 1.1, -0.4];
        let y = l.forward(&x).unwrap();
        l.merge().unwrap();
        assert!(l.is_merged());
        let merged = l.clone();
        l.merge().unwrap();
        assert_eq!(l, merged);
        close(&l.forward(&x).unwrap(), &y, 1e-5);
        assert!(l.backward(&x, &[1.0, 1.0]).is_err());
        assert!(l.set_adapter(vec![0.0; 6], vec![0.0; 4]).is_err());
        assert!(l.set_scaling(Scaling::RankStabilized).is_err());
        assert!(l.update_adapter(&[0.0; 6], &[0.0; 4], 0.1).is_err());
        l.unmerge();
        assert_eq!(l, original);
        l.unmerge();
        assert_eq!(l.forward(&x).unwrap(), y);
    }

    #[test]
    fn initial_b_gradient_is_nonzero_and_a_gradient_is_zero() {
        let l = LoraLinear::new(3, 2, 2, 2.0, base(), 3).unwrap();
        let g = l.backward(&[1.0, 0.5, -0.5], &[1.0, 1.0]).unwrap();
        assert!(g.a.iter().all(|&v| v == 0.0));
        assert!(g.b.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn gradients_match_finite_differences() {
        let l = layer();
        let x = [0.8, -0.6, 0.3, -0.4, 0.9, 1.1];
        let go = [0.7, -1.2, 0.4, 0.5];
        let g = l.backward(&x, &go).unwrap();
        let eps = 1e-3;
        for group in 0..3 {
            let analytic = match group {
                0 => &g.input,
                1 => &g.a,
                _ => &g.b,
            };
            for i in 0..analytic.len() {
                let loss = |delta: f32| {
                    let mut net = l.clone();
                    let mut input = x;
                    match group {
                        0 => input[i] += delta,
                        1 => net.a[i] += delta,
                        _ => net.b[i] += delta,
                    }
                    dot(&net.forward(&input).unwrap(), &go)
                };
                let num = (loss(eps) - loss(-eps)) / (2.0 * f64::from(eps));
                assert!(
                    (f64::from(analytic[i]) - num).abs() < 2e-3,
                    "group {group}, index {i}: {} vs {num}",
                    analytic[i]
                );
            }
        }
    }

    #[test]
    fn training_fits_a_low_rank_target() {
        let mut l = LoraLinear::new(2, 2, 1, 1.0, vec![0.0; 4], 5).unwrap();
        let x = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.5];
        let target: Vec<f32> = x
            .as_chunks::<2>().0.iter()
            .flat_map(|r| {
                let z = 0.8 * r[0] - 0.6 * r[1];
                [z, -2.0 * z]
            })
            .collect();
        let loss = |l: &LoraLinear| -> f32 {
            l.forward(&x)
                .unwrap()
                .iter()
                .zip(&target)
                .map(|(a, b)| (a - b).powi(2))
                .sum()
        };
        let initial = loss(&l);
        for _ in 0..300 {
            let go: Vec<f32> = l
                .forward(&x)
                .unwrap()
                .iter()
                .zip(&target)
                .map(|(a, b)| (a - b) / 4.0)
                .collect();
            let g = l.backward(&x, &go).unwrap();
            l.update_adapter(&g.a, &g.b, 0.05).unwrap();
        }
        assert!(loss(&l) < initial * 0.01, "loss {} vs {initial}", loss(&l));
        assert_eq!(l.base, vec![0.0; 4]);
    }

    #[test]
    fn empty_batch() {
        let l = layer();
        assert!(l.forward(&[]).unwrap().is_empty());
        let g = l.backward(&[], &[]).unwrap();
        assert!(g.input.is_empty());
        assert_eq!(g.a, vec![0.0; 6]);
        assert_eq!(g.b, vec![0.0; 4]);
    }

    #[test]
    fn rejects_invalid_configuration_and_inputs() {
        assert!(LoraLinear::new(0, 2, 1, 1.0, vec![], 0).is_err());
        assert!(LoraLinear::new(3, 2, 0, 1.0, base(), 0).is_err());
        assert!(LoraLinear::new(usize::MAX, 2, 1, 1.0, vec![], 0).is_err());
        assert!(LoraLinear::new(3, 2, 1, f32::NAN, base(), 0).is_err());
        assert!(LoraLinear::new(3, 2, 1, 1.0, vec![0.0; 5], 0).is_err());
        let l = layer();
        assert!(l.forward(&[1.0, 2.0]).is_err());
        assert!(l.forward(&[1.0, f32::INFINITY, 0.0]).is_err());
        assert!(l.backward(&[1.0, 2.0, 3.0], &[1.0]).is_err());
        assert!(l.clone().with_bias(vec![0.0]).is_err());
    }

    #[test]
    fn failed_updates_leave_layer_unchanged() {
        let mut l = layer();
        let original = l.clone();
        assert!(l.set_adapter(vec![0.0; 6], vec![1.0]).is_err());
        assert_eq!(l, original);
        assert!(l.update_adapter(&[1.0; 6], &[f32::MAX; 4], 2.0).is_err());
        assert_eq!(l, original);
        assert!(l.update_adapter(&[0.0; 6], &[0.0; 4], -1.0).is_err());
        assert_eq!(l, original);
    }

    #[test]
    fn failed_merge_leaves_layer_unmerged() {
        let mut l = LoraLinear::new(1, 1, 1, 1.0, vec![f32::MAX], 0).unwrap();
        l.set_adapter(vec![1.0], vec![f32::MAX]).unwrap();
        assert_eq!(l.merge(), Err(Error::NumericalOverflow));
        assert!(!l.is_merged());
    }
}
