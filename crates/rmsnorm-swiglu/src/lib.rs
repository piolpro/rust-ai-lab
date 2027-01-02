//! RMS normalization and SwiGLU feed-forward layers.
//!
//! RMS normalization divides each row by its root mean square:
//! `y[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
//! SwiGLU computes `silu(gate) * up`, where `silu(z) = z / (1 + exp(-z))`.
//! Both layers provide forward and backward passes over row-major batches.

use std::fmt;

/// Errors returned by normalization and SwiGLU operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A dimension is zero or a matrix size overflows.
    InvalidDimension,
    /// Epsilon must be finite and positive.
    InvalidEpsilon,
    /// A buffer has the wrong length or contains a non-finite value.
    InvalidInput(&'static str),
    /// The result is not representable as finite `f32` values.
    NumericalOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension => write!(f, "invalid or overflowing layer dimensions"),
            Self::InvalidEpsilon => write!(f, "epsilon must be finite and positive"),
            Self::InvalidInput(what) => write!(f, "invalid input: {what}"),
            Self::NumericalOverflow => write!(f, "result is not finite"),
        }
    }
}

impl std::error::Error for Error {}

fn check_size(a: usize, b: usize) -> Result<usize, Error> {
    if a == 0 || b == 0 {
        return Err(Error::InvalidDimension);
    }
    a.checked_mul(b).ok_or(Error::InvalidDimension)
}

fn check_vec(v: &[f32], len: usize, what: &'static str) -> Result<(), Error> {
    if v.len() != len || v.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(what));
    }
    Ok(())
}

fn check_batch(v: &[f32], dim: usize, what: &'static str) -> Result<(), Error> {
    if !v.len().is_multiple_of(dim) || v.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(what));
    }
    Ok(())
}

fn finite(v: Vec<f32>) -> Result<Vec<f32>, Error> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(v)
    } else {
        Err(Error::NumericalOverflow)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum::<f64>() as f32
}

fn sigmoid64(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Learnable RMS normalization over the last dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct RmsNorm {
    weight: Vec<f32>,
    eps: f32,
}

impl RmsNorm {
    /// Creates a layer with unit weights and epsilon `1e-5`.
    pub fn new(dim: usize) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::InvalidDimension);
        }
        Self::with_weights(vec![1.0; dim], 1e-5)
    }

    /// Creates a layer with explicit weights and epsilon.
    pub fn with_weights(weight: Vec<f32>, eps: f32) -> Result<Self, Error> {
        if weight.is_empty() {
            return Err(Error::InvalidDimension);
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Error::InvalidEpsilon);
        }
        check_vec(&weight, weight.len(), "normalization weights")?;
        Ok(Self { weight, eps })
    }

    /// Learnable scale weights.
    pub fn weights(&self) -> &[f32] {
        &self.weight
    }

    /// Feature dimension.
    pub fn dim(&self) -> usize {
        self.weight.len()
    }

    fn row_rms(&self, row: &[f32]) -> f64 {
        let ms = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / row.len() as f64;
        (ms + f64::from(self.eps)).sqrt()
    }

    /// Normalizes a row-major `[rows, dim]` batch. An empty batch is allowed.
    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>, Error> {
        check_batch(x, self.dim(), "normalization input")?;
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks_exact(self.dim()) {
            let rms = self.row_rms(row);
            out.extend(
                row.iter()
                    .zip(&self.weight)
                    .map(|(&v, &w)| (f64::from(v) / rms * f64::from(w)) as f32),
            );
        }
        finite(out)
    }

    /// Normalizes `x + residual` without allocating the intermediate sum.
    pub fn add_forward(&self, x: &[f32], residual: &[f32]) -> Result<Vec<f32>, Error> {
        check_batch(x, self.dim(), "normalization input")?;
        check_vec(residual, x.len(), "residual")?;
        let mut out = Vec::with_capacity(x.len());
        let dim = self.dim();
        for (xr, rr) in x.chunks_exact(dim).zip(residual.chunks_exact(dim)) {
            let ms = xr
                .iter()
                .zip(rr)
                .map(|(&a, &b)| (f64::from(a) + f64::from(b)).powi(2))
                .sum::<f64>()
                / dim as f64;
            let rms = (ms + f64::from(self.eps)).sqrt();
            for i in 0..dim {
                let v = f64::from(xr[i]) + f64::from(rr[i]);
                out.push((v / rms * f64::from(self.weight[i])) as f32);
            }
        }
        finite(out)
    }

    /// Backward pass. Returns (gradient w.r.t. input, gradient w.r.t. weights).
    /// Weight gradients are summed over all rows.
    pub fn backward(&self, x: &[f32], grad_out: &[f32]) -> Result<(Vec<f32>, Vec<f32>), Error> {
        check_batch(x, self.dim(), "normalization input")?;
        check_vec(grad_out, x.len(), "output gradient")?;
        let dim = self.dim();
        let mut dx = vec![0.0; x.len()];
        let mut dw = vec![0.0f64; dim];
        for ((row, gr), dr) in x
            .chunks_exact(dim)
            .zip(grad_out.chunks_exact(dim))
            .zip(dx.chunks_exact_mut(dim))
        {
            let rms = self.row_rms(row);
            let mut inner = 0.0;
            for i in 0..dim {
                let n = f64::from(row[i]) / rms;
                dw[i] += f64::from(gr[i]) * n;
                inner += f64::from(gr[i]) * f64::from(self.weight[i]) * n;
            }
            let mean = inner / dim as f64;
            for i in 0..dim {
                let n = f64::from(row[i]) / rms;
                dr[i] = ((f64::from(gr[i]) * f64::from(self.weight[i]) - n * mean) / rms) as f32;
            }
        }
        Ok((finite(dx)?, finite(dw.into_iter().map(|v| v as f32).collect())?))
    }
}

/// Numerically stable logistic sigmoid.
pub fn sigmoid(x: f32) -> f32 {
    sigmoid64(f64::from(x)) as f32
}

/// SiLU (Swish) activation: `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    let z = f64::from(x);
    (z * sigmoid64(z)) as f32
}

fn swiglu_at(gate: f32, up: f32) -> f32 {
    let z = f64::from(gate);
    (z * sigmoid64(z) * f64::from(up)) as f32
}

/// Element-wise `silu(gate) * up`.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, Error> {
    check_vec(gate, gate.len(), "gate")?;
    check_vec(up, gate.len(), "up projection")?;
    finite(gate.iter().zip(up).map(|(&g, &u)| swiglu_at(g, u)).collect())
}

/// Backward pass of element-wise SwiGLU. Returns (`grad_gate`, `grad_up`).
pub fn swiglu_backward(
    gate: &[f32],
    up: &[f32],
    grad_out: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), Error> {
    check_vec(gate, gate.len(), "gate")?;
    check_vec(up, gate.len(), "up projection")?;
    check_vec(grad_out, gate.len(), "output gradient")?;
    let mut dg = Vec::with_capacity(gate.len());
    let mut du = Vec::with_capacity(gate.len());
    for i in 0..gate.len() {
        let g = f64::from(gate[i]);
        let s = sigmoid64(g);
        let act = g * s;
        dg.push((f64::from(grad_out[i]) * f64::from(up[i]) * (s + act * (1.0 - s))) as f32);
        du.push((f64::from(grad_out[i]) * act) as f32);
    }
    Ok((finite(dg)?, finite(du)?))
}

/// Gradients of a [`SwiGluFfn`] forward pass.
#[derive(Debug, Clone, PartialEq)]
pub struct FfnGradients {
    /// Gradient with respect to the input, `[rows, d_model]`.
    pub input: Vec<f32>,
    /// Gradient with respect to the gate matrix, `[hidden, d_model]`.
    pub gate: Vec<f32>,
    /// Gradient with respect to the up matrix, `[hidden, d_model]`.
    pub up: Vec<f32>,
    /// Gradient with respect to the down matrix, `[d_model, hidden]`.
    pub down: Vec<f32>,
}

/// SwiGLU feed-forward network: `down(silu(gate(x)) * up(x))`.
///
/// Every weight matrix is row-major with shape `[out_features, in_features]`.
#[derive(Debug, Clone, PartialEq)]
pub struct SwiGluFfn {
    d_model: usize,
    hidden: usize,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

impl SwiGluFfn {
    /// Constructs the network from its three weight matrices.
    pub fn new(
        d_model: usize,
        hidden: usize,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    ) -> Result<Self, Error> {
        let n = check_size(d_model, hidden)?;
        check_vec(&gate, n, "gate weights")?;
        check_vec(&up, n, "up weights")?;
        check_vec(&down, n, "down weights")?;
        Ok(Self { d_model, hidden, gate, up, down })
    }

    /// Model dimension.
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Hidden dimension.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// Computes the gated hidden activations, `[rows, hidden]`.
    pub fn hidden_activations(&self, x: &[f32]) -> Result<Vec<f32>, Error> {
        check_batch(x, self.d_model, "feed-forward input")?;
        let mut out = Vec::new();
        for row in x.chunks_exact(self.d_model) {
            for h in 0..self.hidden {
                let range = h * self.d_model..(h + 1) * self.d_model;
                out.push(swiglu_at(
                    dot(&self.gate[range.clone()], row),
                    dot(&self.up[range], row),
                ));
            }
        }
        finite(out)
    }

    /// Runs the network on a row-major batch.
    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>, Error> {
        let act = self.hidden_activations(x)?;
        let mut out = Vec::with_capacity(x.len());
        for row in act.chunks_exact(self.hidden) {
            for d in self.down.chunks_exact(self.hidden) {
                out.push(dot(d, row));
            }
        }
        finite(out)
    }

    /// Runs the network and adds its output to the input.
    pub fn forward_residual(&self, x: &[f32]) -> Result<Vec<f32>, Error> {
        let mut out = self.forward(x)?;
        for (o, &v) in out.iter_mut().zip(x) {
            *o += v;
        }
        finite(out)
    }

    /// Computes gradients for the input and all weight matrices.
    pub fn backward(&self, x: &[f32], grad_out: &[f32]) -> Result<FfnGradients, Error> {
        check_batch(x, self.d_model, "feed-forward input")?;
        check_vec(grad_out, x.len(), "output gradient")?;
        let (d, h) = (self.d_model, self.hidden);
        let mut dx = vec![0.0f64; x.len()];
        let mut dg = vec![0.0f64; self.gate.len()];
        let mut du = vec![0.0f64; self.up.len()];
        let mut dd = vec![0.0f64; self.down.len()];

        for (t, (row, go)) in x.chunks_exact(d).zip(grad_out.chunks_exact(d)).enumerate() {
            for j in 0..h {
                let range = j * d..(j + 1) * d;
                let g = dot(&self.gate[range.clone()], row);
                let u = dot(&self.up[range.clone()], row);
                if !g.is_finite() || !u.is_finite() {
                    return Err(Error::NumericalOverflow);
                }
                let mut da = 0.0f64;
                let a = f64::from(swiglu_at(g, u));
                for o in 0..d {
                    da += f64::from(go[o]) * f64::from(self.down[o * h + j]);
                    dd[o * h + j] += f64::from(go[o]) * a;
                }
                let z = f64::from(g);
                let s = sigmoid64(z);
                let grad_g = da * f64::from(u) * (s + z * s * (1.0 - s));
                let grad_u = da * z * s;
                for i in 0..d {
                    let k = j * d + i;
                    dg[k] += grad_g * f64::from(row[i]);
                    du[k] += grad_u * f64::from(row[i]);
                    dx[t * d + i] +=
                        grad_g * f64::from(self.gate[k]) + grad_u * f64::from(self.up[k]);
                }
            }
        }
        let convert = |v: Vec<f64>| finite(v.into_iter().map(|a| a as f32).collect());
        Ok(FfnGradients {
            input: convert(dx)?,
            gate: convert(dg)?,
            up: convert(du)?,
            down: convert(dd)?,
        })
    }
}

/// Computes a LLaMA-style SwiGLU hidden size.
///
/// The base size is (2/3) * 4 * `d_model`, rounded down to a multiple of `multiple`,
/// with a minimum of one multiple.
pub fn default_hidden_size(d_model: usize, multiple: usize) -> Result<usize, Error> {
    if d_model == 0 || multiple == 0 {
        return Err(Error::InvalidDimension);
    }
    let expanded = d_model.checked_mul(8).ok_or(Error::InvalidDimension)? / 3;
    let rounded = expanded / multiple * multiple;
    Ok(rounded.max(multiple))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= tol, "index {i}: {x} != {y}");
        }
    }

    fn ffn() -> SwiGluFfn {
        SwiGluFfn::new(
            2,
            3,
            vec![0.3, -0.7, 0.5, 0.2, -0.4, 0.9],
            vec![-0.2, 0.8, 0.1, -0.6, 0.7, 0.3],
            vec![0.4, -0.5, 0.6, -0.3, 0.2, 0.8],
        )
        .unwrap()
    }

    const EPS: f32 = 1e-3;

    #[test]
    fn rmsnorm_known_values() {
        let n = RmsNorm::with_weights(vec![1.0, 2.0], 1.0).unwrap();
        let r = 13.5f32.sqrt();
        close(&n.forward(&[3.0, 4.0]).unwrap(), &[3.0 / r, 8.0 / r], 1e-6);
        assert_eq!(n.dim(), 2);
        assert_eq!(n.weights(), &[1.0, 2.0]);
    }

    #[test]
    fn rmsnorm_zero_and_empty_inputs() {
        let n = RmsNorm::new(4).unwrap();
        assert_eq!(n.forward(&[0.0; 4]).unwrap(), vec![0.0; 4]);
        assert!(n.forward(&[]).unwrap().is_empty());
        let (dx, dw) = n.backward(&[0.0; 4], &[1.0; 4]).unwrap();
        assert_eq!(dw, vec![0.0; 4]);
        close(&dx, &[1.0 / 1e-5f32.sqrt(); 4], 1e-3);
        assert_eq!(n.backward(&[], &[]).unwrap(), (vec![], vec![0.0; 4]));
    }

    #[test]
    fn rmsnorm_handles_large_values_without_squaring_overflow() {
        let n = RmsNorm::new(2).unwrap();
        close(&n.forward(&[1e30, -1e30]).unwrap(), &[1.0, -1.0], 1e-6);
    }

    #[test]
    fn rmsnorm_is_scale_invariant_for_large_inputs() {
        let n = RmsNorm::new(3).unwrap();
        let x = [1.0, -2.0, 3.0];
        let y: Vec<f32> = x.iter().map(|v| v * 100.0).collect();
        close(&n.forward(&x).unwrap(), &n.forward(&y).unwrap(), 1e-5);
    }

    #[test]
    fn residual_normalization_matches_separate_addition() {
        let n = RmsNorm::new(3).unwrap();
        let x = [0.5, 1.0, -2.0, 3.0, 0.0, 1.0];
        let r = [1.0, -1.0, 0.5, -3.0, 0.0, -1.0];
        let sum: Vec<f32> = x.iter().zip(&r).map(|(a, b)| a + b).collect();
        close(&n.add_forward(&x, &r).unwrap(), &n.forward(&sum).unwrap(), 1e-6);
        assert!(n.add_forward(&x, &r[..3]).is_err());
    }

    #[test]
    fn rmsnorm_gradients_match_finite_differences() {
        let n = RmsNorm::with_weights(vec![0.7, -1.2, 1.5], 0.01).unwrap();
        let x = [0.4, -0.8, 1.3, -0.2, 0.9, 0.6];
        let g = [1.0, -0.5, 0.3, 0.2, 0.8, -1.1];
        let (dx, dw) = n.backward(&x, &g).unwrap();
        for i in 0..x.len() {
            let (mut p, mut m) = (x, x);
            p[i] += EPS;
            m[i] -= EPS;
            let num = (dot(&n.forward(&p).unwrap(), &g) - dot(&n.forward(&m).unwrap(), &g))
                / (2.0 * EPS);
            assert!((dx[i] - num).abs() < 2e-3, "{i}: {} vs {num}", dx[i]);
        }
        for i in 0..3 {
            let (mut p, mut m) = (n.weights().to_vec(), n.weights().to_vec());
            p[i] += EPS;
            m[i] -= EPS;
            let fp = RmsNorm::with_weights(p, 0.01).unwrap().forward(&x).unwrap();
            let fm = RmsNorm::with_weights(m, 0.01).unwrap().forward(&x).unwrap();
            let num = (dot(&fp, &g) - dot(&fm, &g)) / (2.0 * EPS);
            assert!((dw[i] - num).abs() < 2e-3);
        }
    }

    #[test]
    fn activations_are_stable_at_extremes() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(sigmoid(1000.0), 1.0);
        assert_eq!(sigmoid(-1000.0), 0.0);
        assert_eq!(silu(0.0), 0.0);
        close(&swiglu(&[-1000.0, 0.0, 1000.0], &[2.0; 3]).unwrap(), &[0.0, 0.0, 2000.0], 1e-5);
        let (dg, du) = swiglu_backward(&[-1000.0, 1000.0], &[2.0, 2.0], &[1.0, 1.0]).unwrap();
        close(&dg, &[0.0, 2.0], 1e-5);
        close(&du, &[0.0, 1000.0], 1e-5);
    }

    #[test]
    fn elementwise_swiglu_gradients() {
        let gate = [-2.0, -0.3, 0.0, 0.8, 2.5];
        let up = [0.5, -1.0, 2.0, 1.5, -0.7];
        let go = [1.0, 0.2, -0.4, 0.9, 1.2];
        let (dg, du) = swiglu_backward(&gate, &up, &go).unwrap();
        for i in 0..gate.len() {
            let (mut p, mut m) = (gate, gate);
            p[i] += EPS;
            m[i] -= EPS;
            let ng = (swiglu(&p, &up).unwrap()[i] - swiglu(&m, &up).unwrap()[i]) * go[i]
                / (2.0 * EPS);
            let (mut p, mut m) = (up, up);
            p[i] += EPS;
            m[i] -= EPS;
            let nu = (swiglu(&gate, &p).unwrap()[i] - swiglu(&gate, &m).unwrap()[i]) * go[i]
                / (2.0 * EPS);
            assert!((dg[i] - ng).abs() < 2e-3);
            assert!((du[i] - nu).abs() < 2e-3);
        }
    }

    #[test]
    fn ffn_known_forward_and_residual() {
        let f = SwiGluFfn::new(1, 1, vec![2.0], vec![3.0], vec![0.5]).unwrap();
        let expected = 0.5 * silu(2.0) * 3.0;
        close(&f.forward(&[1.0]).unwrap(), &[expected], 1e-6);
        close(&f.forward_residual(&[1.0]).unwrap(), &[1.0 + expected], 1e-6);
        assert_eq!((f.d_model(), f.hidden()), (1, 1));
    }

    #[test]
    fn ffn_rows_are_independent() {
        let f = ffn();
        let mut expected = f.forward(&[0.5, -1.0]).unwrap();
        expected.extend(f.forward(&[2.0, 0.3]).unwrap());
        close(&f.forward(&[0.5, -1.0, 2.0, 0.3]).unwrap(), &expected, 1e-6);
        assert!(f.forward(&[]).unwrap().is_empty());
        assert_eq!(f.backward(&[], &[]).unwrap().down, vec![0.0; 6]);
    }

    #[test]
    fn ffn_gradients_match_finite_differences() {
        let f = ffn();
        let x = [0.6, -0.9, 1.1, 0.4];
        let g = [0.7, -0.3, -0.8, 1.2];
        let grads = f.backward(&x, &g).unwrap();
        let loss = |net: &SwiGluFfn, input: &[f32]| dot(&net.forward(input).unwrap(), &g);
        for group in 0..4 {
            let analytic = match group {
                0 => &grads.input,
                1 => &grads.gate,
                2 => &grads.up,
                _ => &grads.down,
            };
            for i in 0..analytic.len() {
                let perturbed = |delta: f32| {
                    let mut net = f.clone();
                    let mut input = x;
                    match group {
                        0 => input[i] += delta,
                        1 => net.gate[i] += delta,
                        2 => net.up[i] += delta,
                        _ => net.down[i] += delta,
                    }
                    loss(&net, &input)
                };
                let num = (perturbed(EPS) - perturbed(-EPS)) / (2.0 * EPS);
                assert!(
                    (analytic[i] - num).abs() < 3e-3,
                    "group {group}, index {i}: {} vs {num}",
                    analytic[i]
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs_and_overflow() {
        assert_eq!(RmsNorm::new(0).unwrap_err(), Error::InvalidDimension);
        for eps in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                RmsNorm::with_weights(vec![1.0], eps).unwrap_err(),
                Error::InvalidEpsilon
            );
        }
        let n = RmsNorm::new(2).unwrap();
        assert!(n.forward(&[1.0]).is_err());
        assert!(n.forward(&[f32::NAN, 0.0]).is_err());
        assert!(n.backward(&[1.0, 2.0], &[1.0]).is_err());
        assert!(swiglu(&[1.0], &[]).is_err());
        assert_eq!(swiglu(&[1e30], &[1e30]).unwrap_err(), Error::NumericalOverflow);
        assert!(SwiGluFfn::new(usize::MAX, 2, vec![], vec![], vec![]).is_err());
        assert!(SwiGluFfn::new(2, 2, vec![0.0; 3], vec![0.0; 4], vec![0.0; 4]).is_err());
        assert!(ffn().forward(&[1.0, 2.0, 3.0]).is_err());
    }

    #[test]
    fn hidden_size_convention() {
        assert_eq!(default_hidden_size(4096, 256).unwrap(), 10752);
        assert_eq!(default_hidden_size(1, 8).unwrap(), 8);
        assert!(default_hidden_size(0, 8).is_err());
        assert!(default_hidden_size(8, 0).is_err());
        assert!(default_hidden_size(usize::MAX, 8).is_err());
    }
}
