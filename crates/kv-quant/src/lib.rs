//! Symmetric group-wise Int8 / Int4 quantization for LLM KV-cache tensors.
//!
//! A tensor is split into contiguous groups of `group_size` elements. Each
//! group gets one `f32` scale `s = max(|x|) / qmax`, and every element is
//! stored as `round(x / s)` clamped to `[-qmax, qmax]`
//! (`qmax = 127` for Int8, `7` for Int4). Dequantization is `q * s`.
//!
//! Int4 codes can additionally be packed two per byte with [`pack_int4`].

use std::fmt;

/// Quantization bit width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitWidth {
    Int8,
    Int4,
}

impl BitWidth {
    /// Largest representable magnitude for symmetric quantization.
    pub fn qmax(self) -> i8 {
        match self {
            BitWidth::Int8 => 127,
            BitWidth::Int4 => 7,
        }
    }
}

/// Errors from quantization routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    /// `group_size` must be at least 1.
    ZeroGroupSize,
    /// Input contains NaN or infinity.
    NonFiniteValue,
    /// Two slices that should have the same length do not.
    LengthMismatch { expected: usize, got: usize },
    /// Packed data does not contain enough nibbles.
    PackedTooShort { needed_bytes: usize, got: usize },
    /// A code is outside the range allowed by the bit width.
    CodeOutOfRange { index: usize, code: i8 },
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuantError::ZeroGroupSize => write!(f, "group_size must be at least 1"),
            QuantError::NonFiniteValue => write!(f, "input contains NaN or infinity"),
            QuantError::LengthMismatch { expected, got } => {
                write!(f, "length mismatch: expected {expected}, got {got}")
            }
            QuantError::PackedTooShort { needed_bytes, got } => {
                write!(f, "packed data too short: need {needed_bytes} bytes, got {got}")
            }
            QuantError::CodeOutOfRange { index, code } => {
                write!(f, "code {code} at index {index} out of range")
            }
        }
    }
}

impl std::error::Error for QuantError {}

/// A quantized tensor: one signed code per element plus one scale per group.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedTensor {
    pub bits: BitWidth,
    pub group_size: usize,
    pub len: usize,
    /// One scale per group (`len.div_ceil(group_size)` entries).
    pub scales: Vec<f32>,
    /// Signed codes, one per element.
    pub codes: Vec<i8>,
}

impl QuantizedTensor {
    /// Number of groups.
    pub fn num_groups(&self) -> usize {
        self.scales.len()
    }

    /// Approximate storage in bits: codes plus 32-bit scales.
    pub fn storage_bits(&self) -> usize {
        let code_bits = match self.bits {
            BitWidth::Int8 => 8,
            BitWidth::Int4 => 4,
        };
        self.len * code_bits + self.scales.len() * 32
    }

    /// Compression ratio versus storing the tensor as `f32`.
    pub fn compression_ratio(&self) -> f32 {
        let bits = self.storage_bits();
        if bits == 0 {
            1.0
        } else {
            (self.len * 32) as f32 / bits as f32
        }
    }
}

/// Quantizes `values` symmetrically per group.
pub fn quantize(
    values: &[f32],
    bits: BitWidth,
    group_size: usize,
) -> Result<QuantizedTensor, QuantError> {
    if group_size == 0 {
        return Err(QuantError::ZeroGroupSize);
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(QuantError::NonFiniteValue);
    }
    let qmax = bits.qmax();
    let mut scales = Vec::with_capacity(values.len().div_ceil(group_size));
    let mut codes = Vec::with_capacity(values.len());

    for group in values.chunks(group_size) {
        let max_abs = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if max_abs == 0.0 {
            1.0
        } else {
            max_abs / f32::from(qmax)
        };
        for &v in group {
            let q = (v / scale).round().clamp(-f32::from(qmax), f32::from(qmax));
            codes.push(q as i8);
        }
        scales.push(scale);
    }

    Ok(QuantizedTensor {
        bits,
        group_size,
        len: values.len(),
        scales,
        codes,
    })
}

/// Reconstructs approximate `f32` values from a quantized tensor.
pub fn dequantize(q: &QuantizedTensor) -> Vec<f32> {
    q.codes
        .iter()
        .enumerate()
        .map(|(i, &c)| f32::from(c) * q.scales[i / q.group_size])
        .collect()
}

/// Packs Int4 codes two per byte (low nibble first), in two's complement.
pub fn pack_int4(codes: &[i8]) -> Result<Vec<u8>, QuantError> {
    let mut out = Vec::with_capacity(codes.len().div_ceil(2));
    for (i, &c) in codes.iter().enumerate() {
        if !(-8..=7).contains(&c) {
            return Err(QuantError::CodeOutOfRange { index: i, code: c });
        }
    }
    for pair in codes.chunks(2) {
        let lo = (pair[0] as u8) & 0x0f;
        let hi = if pair.len() == 2 { (pair[1] as u8) & 0x0f } else { 0 };
        out.push(lo | (hi << 4));
    }
    Ok(out)
}

/// Unpacks `len` Int4 codes previously produced by [`pack_int4`].
pub fn unpack_int4(packed: &[u8], len: usize) -> Result<Vec<i8>, QuantError> {
    let needed = len.div_ceil(2);
    if packed.len() < needed {
        return Err(QuantError::PackedTooShort {
            needed_bytes: needed,
            got: packed.len(),
        });
    }
    let sign_extend = |n: u8| -> i8 {
        if n & 0x08 != 0 {
            (n | 0xf0) as i8
        } else {
            n as i8
        }
    };
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let byte = packed[i / 2];
        let nibble = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
        out.push(sign_extend(nibble));
    }
    Ok(out)
}

/// Reconstruction error statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorMetrics {
    /// Mean squared error.
    pub mse: f64,
    /// Maximum absolute error.
    pub max_abs_error: f32,
    /// Mean absolute error.
    pub mean_abs_error: f64,
}

/// Compares original values with their reconstruction.
pub fn error_metrics(original: &[f32], reconstructed: &[f32]) -> Result<ErrorMetrics, QuantError> {
    if original.len() != reconstructed.len() {
        return Err(QuantError::LengthMismatch {
            expected: original.len(),
            got: reconstructed.len(),
        });
    }
    if original.is_empty() {
        return Ok(ErrorMetrics {
            mse: 0.0,
            max_abs_error: 0.0,
            mean_abs_error: 0.0,
        });
    }
    let mut sq = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&a, &b) in original.iter().zip(reconstructed) {
        let d = a - b;
        sq += f64::from(d) * f64::from(d);
        abs_sum += f64::from(d.abs());
        max_abs = max_abs.max(d.abs());
    }
    let n = original.len() as f64;
    Ok(ErrorMetrics {
        mse: sq / n,
        max_abs_error: max_abs,
        mean_abs_error: abs_sum / n,
    })
}

/// Convenience: quantize, dequantize, and measure the reconstruction error.
pub fn quantization_error(
    values: &[f32],
    bits: BitWidth,
    group_size: usize,
) -> Result<ErrorMetrics, QuantError> {
    let q = quantize(values, bits, group_size)?;
    error_metrics(values, &dequantize(&q))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<f32> {
        let mut state = 12345u64;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    #[test]
    fn int8_error_is_bounded_by_half_scale() {
        let x = sample(1000);
        let q = quantize(&x, BitWidth::Int8, 64).unwrap();
        assert_eq!(q.num_groups(), 1000usize.div_ceil(64));
        let m = error_metrics(&x, &dequantize(&q)).unwrap();
        for (g, &s) in q.scales.iter().enumerate() {
            let start = g * 64;
            let end = (start + 64).min(x.len());
            let deq = dequantize(&q);
            for i in start..end {
                assert!((x[i] - deq[i]).abs() <= s / 2.0 + 1e-6);
            }
        }
        assert!(m.max_abs_error < 2.0 / 127.0 + 1e-6);
    }

    #[test]
    fn int8_is_more_accurate_than_int4() {
        let x = sample(2048);
        let e8 = quantization_error(&x, BitWidth::Int8, 32).unwrap();
        let e4 = quantization_error(&x, BitWidth::Int4, 32).unwrap();
        assert!(e8.mse < e4.mse, "int8 mse {} vs int4 mse {}", e8.mse, e4.mse);
        assert!(e8.max_abs_error < e4.max_abs_error);
    }

    #[test]
    fn smaller_groups_reduce_error() {
        let mut x = sample(1024);
        // Inject an outlier so coarse groups suffer.
        x[500] = 50.0;
        let coarse = quantization_error(&x, BitWidth::Int4, 1024).unwrap();
        let fine = quantization_error(&x, BitWidth::Int4, 32).unwrap();
        assert!(fine.mse < coarse.mse);
    }

    #[test]
    fn codes_stay_in_range() {
        let x = sample(300);
        for bits in [BitWidth::Int8, BitWidth::Int4] {
            let q = quantize(&x, bits, 50).unwrap();
            let qmax = bits.qmax();
            assert!(q.codes.iter().all(|&c| c >= -qmax && c <= qmax));
        }
    }

    #[test]
    fn zero_tensor_roundtrips_exactly() {
        let x = vec![0.0f32; 10];
        let q = quantize(&x, BitWidth::Int4, 4).unwrap();
        assert!(dequantize(&q).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn empty_input() {
        let q = quantize(&[], BitWidth::Int8, 8).unwrap();
        assert!(q.codes.is_empty() && q.scales.is_empty());
        assert!(dequantize(&q).is_empty());
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert_eq!(quantize(&[1.0], BitWidth::Int8, 0).unwrap_err(), QuantError::ZeroGroupSize);
        assert_eq!(
            quantize(&[1.0, f32::INFINITY], BitWidth::Int8, 2).unwrap_err(),
            QuantError::NonFiniteValue
        );
        assert!(error_metrics(&[1.0], &[1.0, 2.0]).is_err());
    }

    #[test]
    fn int4_pack_roundtrip() {
        let x = sample(333);
        let q = quantize(&x, BitWidth::Int4, 16).unwrap();
        let packed = pack_int4(&q.codes).unwrap();
        assert_eq!(packed.len(), 333usize.div_ceil(2));
        assert_eq!(unpack_int4(&packed, 333).unwrap(), q.codes);
        assert!(unpack_int4(&packed[..10], 333).is_err());
        assert!(pack_int4(&[3, -9]).is_err());
    }

    #[test]
    fn metrics_values() {
        let m = error_metrics(&[1.0, 2.0, 3.0], &[1.0, 3.0, 1.0]).unwrap();
        assert!((m.mse - 5.0 / 3.0).abs() < 1e-12);
        assert_eq!(m.max_abs_error, 2.0);
        assert!((m.mean_abs_error - 1.0).abs() < 1e-12);
    }

    #[test]
    fn compression_ratio_makes_sense() {
        let x = sample(1024);
        let q8 = quantize(&x, BitWidth::Int8, 64).unwrap();
        let q4 = quantize(&x, BitWidth::Int4, 64).unwrap();
        assert!(q8.compression_ratio() > 3.5 && q8.compression_ratio() < 4.0);
        assert!(q4.compression_ratio() > 6.0 && q4.compression_ratio() < 8.0);
    }
}
