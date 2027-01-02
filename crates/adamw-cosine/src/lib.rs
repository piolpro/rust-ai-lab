//! AdamW optimization with linear warmup and cosine learning-rate decay.
//!
//! AdamW applies weight decay separately from the adaptive gradient update.
//! The optimizer supports an optional per-parameter decay mask, AMSGrad,
//! global gradient-norm clipping, and atomic updates: a failed step changes
//! neither the parameters nor the optimizer state.

use std::f64::consts::PI;
use std::fmt;

/// Errors returned by the optimizer, scheduler, and gradient clipping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Invalid hyperparameter.
    InvalidConfig(&'static str),
    /// Buffers have different lengths.
    LengthMismatch,
    /// A buffer contains NaN or infinity.
    NonFiniteInput(&'static str),
    /// A computed value cannot be represented.
    NumericalOverflow,
    /// The update counter reached `u64::MAX`.
    StepOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(s) => write!(f, "invalid configuration: {s}"),
            Self::LengthMismatch => write!(f, "buffer lengths do not match"),
            Self::NonFiniteInput(s) => write!(f, "{s} contains a non-finite value"),
            Self::NumericalOverflow => write!(f, "numerical overflow during optimization"),
            Self::StepOverflow => write!(f, "optimizer step counter overflow"),
        }
    }
}

impl std::error::Error for Error {}

fn check_finite(v: &[f32], name: &'static str) -> Result<(), Error> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFiniteInput(name))
    }
}

fn valid_lr(lr: f32) -> bool {
    lr.is_finite() && lr >= 0.0
}

/// AdamW hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWConfig {
    /// Default learning rate.
    pub lr: f32,
    /// Exponential decay of the first moment.
    pub beta1: f32,
    /// Exponential decay of the second moment.
    pub beta2: f32,
    /// Small constant added to the denominator.
    pub eps: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Use the maximum second moment observed so far (AMSGrad).
    pub amsgrad: bool,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            amsgrad: false,
        }
    }
}

impl AdamWConfig {
    /// Checks that all hyperparameters are finite and within their valid ranges.
    pub fn validate(&self) -> Result<(), Error> {
        if !valid_lr(self.lr) {
            return Err(Error::InvalidConfig("learning rate must be finite and non-negative"));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(Error::InvalidConfig("beta values must be in [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(Error::InvalidConfig("epsilon must be finite and positive"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(Error::InvalidConfig("weight decay must be finite and non-negative"));
        }
        Ok(())
    }
}

/// Stateful AdamW optimizer for one contiguous parameter vector.
#[derive(Debug, Clone, PartialEq)]
pub struct AdamW {
    config: AdamWConfig,
    m: Vec<f64>,
    v: Vec<f64>,
    v_max: Vec<f64>,
    decay_mask: Vec<bool>,
    steps: u64,
}

impl AdamW {
    /// Creates an optimizer. Every parameter receives weight decay by default.
    pub fn new(num_params: usize, config: AdamWConfig) -> Result<Self, Error> {
        Self::with_decay_mask(vec![true; num_params], config)
    }

    /// Creates an optimizer with a decay mask.
    /// Set `false` for parameters such as biases and normalization scales.
    pub fn with_decay_mask(decay_mask: Vec<bool>, config: AdamWConfig) -> Result<Self, Error> {
        config.validate()?;
        let n = decay_mask.len();
        Ok(Self {
            config,
            m: vec![0.0; n],
            v: vec![0.0; n],
            v_max: vec![0.0; if config.amsgrad { n } else { 0 }],
            decay_mask,
            steps: 0,
        })
    }

    /// Number of successful updates.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Optimizer configuration.
    pub fn config(&self) -> &AdamWConfig {
        &self.config
    }

    /// First-moment estimates.
    pub fn first_moment(&self) -> &[f64] {
        &self.m
    }

    /// Second-moment estimates.
    pub fn second_moment(&self) -> &[f64] {
        &self.v
    }

    /// Clears moments and the step counter, keeping the configuration.
    pub fn reset(&mut self) {
        self.m.fill(0.0);
        self.v.fill(0.0);
        self.v_max.fill(0.0);
        self.steps = 0;
    }

    /// Performs an update using the configured learning rate.
    pub fn step(&mut self, params: &mut [f32], grads: &[f32]) -> Result<(), Error> {
        self.step_with_lr(params, grads, self.config.lr)
    }

    /// Performs an update using an explicit learning rate, typically from a scheduler.
    pub fn step_with_lr(&mut self, params: &mut [f32], grads: &[f32], lr: f32) -> Result<(), Error> {
        let n = self.m.len();
        if params.len() != n || grads.len() != n {
            return Err(Error::LengthMismatch);
        }
        if !valid_lr(lr) {
            return Err(Error::InvalidConfig("learning rate must be finite and non-negative"));
        }
        check_finite(params, "parameters")?;
        check_finite(grads, "gradients")?;
        let t = self.steps.checked_add(1).ok_or(Error::StepOverflow)?;
        let c = self.config;
        let (b1, b2) = (f64::from(c.beta1), f64::from(c.beta2));
        let c1 = 1.0 - b1.powf(t as f64);
        let c2 = 1.0 - b2.powf(t as f64);
        let lr = f64::from(lr);

        let mut next_params = Vec::with_capacity(n);
        let mut next_m = Vec::with_capacity(n);
        let mut next_v = Vec::with_capacity(n);
        let mut next_max = Vec::with_capacity(self.v_max.len());
        for i in 0..n {
            let g = f64::from(grads[i]);
            let m = b1 * self.m[i] + (1.0 - b1) * g;
            let v = b2 * self.v[i] + (1.0 - b2) * g * g;
            let effective_v = if c.amsgrad {
                let max = self.v_max[i].max(v);
                next_max.push(max);
                max
            } else {
                v
            };
            let decay = if self.decay_mask[i] {
                1.0 - lr * f64::from(c.weight_decay)
            } else {
                1.0
            };
            let adaptive = (m / c1) / ((effective_v / c2).sqrt() + f64::from(c.eps));
            let p = (f64::from(params[i]) * decay - lr * adaptive) as f32;
            if !p.is_finite() || !m.is_finite() || !v.is_finite() {
                return Err(Error::NumericalOverflow);
            }
            next_params.push(p);
            next_m.push(m);
            next_v.push(v);
        }
        params.copy_from_slice(&next_params);
        self.m = next_m;
        self.v = next_v;
        self.v_max = next_max;
        self.steps = t;
        Ok(())
    }

    /// Uses the schedule value for the current step, then advances the optimizer.
    /// Returns the learning rate that was used.
    pub fn scheduled_step(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        schedule: &CosineSchedule,
    ) -> Result<f32, Error> {
        let lr = schedule.lr_at(self.steps);
        self.step_with_lr(params, grads, lr)?;
        Ok(lr)
    }
}

/// Clips gradients in place to a global L2 norm.
///
/// Returns the norm before clipping. If the input is invalid, the buffer is unchanged.
pub fn clip_grad_norm(grads: &mut [f32], max_norm: f32) -> Result<f64, Error> {
    if !valid_lr(max_norm) {
        return Err(Error::InvalidConfig("maximum gradient norm must be finite and non-negative"));
    }
    check_finite(grads, "gradients")?;
    let norm = grads
        .iter()
        .map(|&g| f64::from(g) * f64::from(g))
        .sum::<f64>()
        .sqrt();
    let max = f64::from(max_norm);
    if norm > max {
        let factor = max / norm;
        for g in grads {
            *g = (f64::from(*g) * factor) as f32;
        }
    }
    Ok(norm)
}

/// Linear warmup followed by cosine decay.
///
/// Steps are zero-based:
/// - If `warmup_steps > 0`, step 0 uses `max_lr / warmup_steps` and step
///   `warmup_steps - 1` uses `max_lr`.
/// - Step `warmup_steps` also uses `max_lr`.
/// - From there the rate decays to `min_lr` at `total_steps`.
/// - All later steps use `min_lr`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosineSchedule {
    max_lr: f32,
    min_lr: f32,
    warmup_steps: u64,
    total_steps: u64,
}

impl CosineSchedule {
    /// Creates a schedule. Requires `total_steps > 0` and `warmup_steps <= total_steps`.
    pub fn new(
        max_lr: f32,
        min_lr: f32,
        warmup_steps: u64,
        total_steps: u64,
    ) -> Result<Self, Error> {
        if !valid_lr(max_lr) || !valid_lr(min_lr) || min_lr > max_lr {
            return Err(Error::InvalidConfig("require finite 0 <= min_lr <= max_lr"));
        }
        if total_steps == 0 || warmup_steps > total_steps {
            return Err(Error::InvalidConfig(
                "require total_steps > 0 and warmup_steps <= total_steps",
            ));
        }
        Ok(Self { max_lr, min_lr, warmup_steps, total_steps })
    }

    /// Learning rate for a zero-based optimizer step.
    pub fn lr_at(&self, step: u64) -> f32 {
        if step >= self.total_steps {
            return self.min_lr;
        }
        if step < self.warmup_steps {
            let fraction = (step as f64 + 1.0) / self.warmup_steps as f64;
            return (f64::from(self.max_lr) * fraction) as f32;
        }
        let progress =
            (step - self.warmup_steps) as f64 / (self.total_steps - self.warmup_steps) as f64;
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        (f64::from(self.min_lr) + (f64::from(self.max_lr) - f64::from(self.min_lr)) * cosine)
            as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }

    #[test]
    fn first_and_second_steps_match_formulas() {
        let cfg = AdamWConfig {
            lr: 0.1,
            beta1: 0.5,
            beta2: 0.5,
            eps: 0.1,
            weight_decay: 0.2,
            amsgrad: false,
        };
        let mut opt = AdamW::new(1, cfg).unwrap();
        let mut p = [2.0];
        opt.step(&mut p, &[3.0]).unwrap();
        let first = 2.0 * (1.0 - 0.1 * 0.2) - 0.1 * 3.0 / (3.0 + 0.1);
        close(p[0], first);

        opt.step(&mut p, &[-1.0]).unwrap();
        let m1: f64 = 1.5;
        let v1: f64 = 4.5;
        let m: f64 = 0.5 * m1 - 0.5;
        let v: f64 = 0.5 * v1 + 0.5;
        let second = f64::from(first) * 0.98 - 0.1 * (m / 0.75) / ((v / 0.75).sqrt() + 0.1);
        close(p[0], second as f32);
        assert_eq!(opt.steps(), 2);
        assert_eq!(opt.first_moment(), &[m]);
        assert_eq!(opt.second_moment(), &[v]);
    }

    #[test]
    fn decay_mask_excludes_selected_parameters() {
        let cfg = AdamWConfig { lr: 0.1, weight_decay: 0.5, ..Default::default() };
        let mut opt = AdamW::with_decay_mask(vec![true, false], cfg).unwrap();
        let mut p = [2.0, 2.0];
        opt.step(&mut p, &[0.0, 0.0]).unwrap();
        close(p[0], 1.9);
        close(p[1], 2.0);
    }

    #[test]
    fn converges_on_quadratic_objective() {
        let cfg = AdamWConfig {
            lr: 0.05,
            weight_decay: 0.0,
            ..Default::default()
        };
        let mut opt = AdamW::new(3, cfg).unwrap();
        let target = [3.0, -2.0, 0.5];
        let mut p = [0.0; 3];
        for _ in 0..500 {
            let g: Vec<f32> = p.iter().zip(&target).map(|(a, b)| 2.0 * (a - b)).collect();
            opt.step(&mut p, &g).unwrap();
        }
        for (a, b) in p.iter().zip(target) {
            assert!((a - b).abs() < 1e-3, "{p:?}");
        }
    }

    #[test]
    fn amsgrad_retains_maximum_second_moment() {
        let cfg = AdamWConfig { lr: 0.1, weight_decay: 0.0, ..Default::default() };
        let mut normal = AdamW::new(1, cfg).unwrap();
        let mut ams = AdamW::new(1, AdamWConfig { amsgrad: true, ..cfg }).unwrap();
        let (mut a, mut b) = ([0.0], [0.0]);
        normal.step(&mut a, &[10.0]).unwrap();
        ams.step(&mut b, &[10.0]).unwrap();
        close(a[0], b[0]);
        let (pa, pb) = (a[0], b[0]);
        normal.step(&mut a, &[0.0]).unwrap();
        ams.step(&mut b, &[0.0]).unwrap();
        assert_eq!(normal.second_moment(), ams.second_moment());
        assert!((b[0] - pb).abs() < (a[0] - pa).abs());
    }

    #[test]
    fn reset_restores_initial_state() {
        let mut opt = AdamW::new(2, AdamWConfig { amsgrad: true, ..Default::default() }).unwrap();
        let initial = opt.clone();
        opt.step(&mut [1.0, 2.0], &[0.5, -0.5]).unwrap();
        opt.reset();
        assert_eq!(opt, initial);
    }

    #[test]
    fn failed_steps_are_atomic() {
        let cfg = AdamWConfig { lr: f32::MAX, weight_decay: 0.0, ..Default::default() };
        let mut opt = AdamW::new(2, cfg).unwrap();
        let initial = opt.clone();
        let mut p = [0.0, f32::MAX];
        let original = p;
        assert_eq!(opt.step(&mut p, &[1.0, -1.0]), Err(Error::NumericalOverflow));
        assert_eq!(p, original);
        assert_eq!(opt, initial);

        assert_eq!(opt.step(&mut p, &[1.0]), Err(Error::LengthMismatch));
        assert!(opt.step(&mut p, &[f32::NAN, 0.0]).is_err());
        assert!(opt.step_with_lr(&mut p, &[0.0, 0.0], -1.0).is_err());
        assert!(opt.step(&mut [f32::INFINITY, 0.0], &[0.0, 0.0]).is_err());
        assert_eq!(p, original);
        assert_eq!(opt, initial);

        opt.steps = u64::MAX;
        assert_eq!(opt.step(&mut p, &[0.0, 0.0]), Err(Error::StepOverflow));
        assert_eq!(p, original);
    }

    #[test]
    fn rejects_invalid_optimizer_configuration() {
        let d = AdamWConfig::default();
        for cfg in [
            AdamWConfig { lr: -1.0, ..d },
            AdamWConfig { lr: f32::NAN, ..d },
            AdamWConfig { beta1: 1.0, ..d },
            AdamWConfig { beta2: -0.1, ..d },
            AdamWConfig { eps: 0.0, ..d },
            AdamWConfig { weight_decay: f32::INFINITY, ..d },
        ] {
            assert!(AdamW::new(1, cfg).is_err());
        }
    }

    #[test]
    fn zero_betas_and_empty_parameters() {
        let cfg = AdamWConfig {
            lr: 0.1,
            beta1: 0.0,
            beta2: 0.0,
            eps: 1.0,
            weight_decay: 0.0,
            amsgrad: false,
        };
        let mut opt = AdamW::new(1, cfg).unwrap();
        let mut p = [0.0];
        opt.step(&mut p, &[-1.0]).unwrap();
        close(p[0], 0.05);
        let mut empty = AdamW::new(0, AdamWConfig::default()).unwrap();
        empty.step(&mut [], &[]).unwrap();
        assert_eq!(empty.steps(), 1);
    }

    #[test]
    fn clips_global_norm() {
        let mut g = [3.0, -4.0];
        assert_eq!(clip_grad_norm(&mut g, 10.0).unwrap(), 5.0);
        assert_eq!(g, [3.0, -4.0]);
        assert_eq!(clip_grad_norm(&mut g, 2.5).unwrap(), 5.0);
        close(g[0], 1.5);
        close(g[1], -2.0);
        clip_grad_norm(&mut g, 0.0).unwrap();
        assert_eq!(g, [0.0, 0.0]);

        let mut huge = [f32::MAX, f32::MAX];
        assert!(clip_grad_norm(&mut huge, 1.0).unwrap().is_finite());
        close(huge[0], std::f32::consts::FRAC_1_SQRT_2);
    }

    #[test]
    fn invalid_clipping_preserves_gradients() {
        let mut g = [4.0, f32::INFINITY];
        assert!(clip_grad_norm(&mut g, 1.0).is_err());
        assert_eq!(g, [4.0, f32::INFINITY]);
        let mut h = [4.0];
        assert!(clip_grad_norm(&mut h, f32::NAN).is_err());
        assert_eq!(h, [4.0]);
        assert_eq!(clip_grad_norm(&mut [], 1.0).unwrap(), 0.0);
    }

    #[test]
    fn schedule_warmup_cosine_and_floor() {
        let s = CosineSchedule::new(1.0, 0.2, 4, 12).unwrap();
        close(s.lr_at(0), 0.25);
        close(s.lr_at(1), 0.5);
        close(s.lr_at(3), 1.0);
        close(s.lr_at(4), 1.0);
        close(s.lr_at(6), 0.2 + 0.8 * 0.5 * (1.0 + std::f32::consts::FRAC_1_SQRT_2));
        close(s.lr_at(8), 0.6);
        close(s.lr_at(12), 0.2);
        close(s.lr_at(u64::MAX), 0.2);
        for t in 0..3 {
            assert!(s.lr_at(t) < s.lr_at(t + 1));
        }
        for t in 4..12 {
            assert!(s.lr_at(t) > s.lr_at(t + 1));
        }
    }

    #[test]
    fn schedule_edge_cases() {
        let no_warmup = CosineSchedule::new(0.5, 0.0, 0, 2).unwrap();
        close(no_warmup.lr_at(0), 0.5);
        close(no_warmup.lr_at(1), 0.25);
        close(no_warmup.lr_at(2), 0.0);
        let all_warmup = CosineSchedule::new(0.5, 0.1, 2, 2).unwrap();
        close(all_warmup.lr_at(0), 0.25);
        close(all_warmup.lr_at(1), 0.5);
        close(all_warmup.lr_at(2), 0.1);
        assert!(CosineSchedule::new(1.0, 2.0, 0, 10).is_err());
        assert!(CosineSchedule::new(1.0, -1.0, 0, 10).is_err());
        assert!(CosineSchedule::new(f32::INFINITY, 0.0, 0, 10).is_err());
        assert!(CosineSchedule::new(1.0, 0.0, 0, 0).is_err());
        assert!(CosineSchedule::new(1.0, 0.0, 11, 10).is_err());
    }

    #[test]
    fn scheduled_steps_follow_optimizer_counter() {
        let s = CosineSchedule::new(0.1, 0.01, 2, 6).unwrap();
        let cfg = AdamWConfig::default();
        let mut a = AdamW::new(1, cfg).unwrap();
        let mut b = AdamW::new(1, cfg).unwrap();
        let (mut pa, mut pb) = ([1.0], [1.0]);
        for t in 0..8 {
            let lr = a.scheduled_step(&mut pa, &[0.5], &s).unwrap();
            assert_eq!(lr, s.lr_at(t));
            b.step_with_lr(&mut pb, &[0.5], s.lr_at(t)).unwrap();
        }
        assert_eq!(pa, pb);
        assert!(a.scheduled_step(&mut pa, &[f32::NAN], &s).is_err());
        assert_eq!(a.steps(), 8);
    }
}
