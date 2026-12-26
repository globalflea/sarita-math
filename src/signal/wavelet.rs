// Copyright (c) 2026 the Sarita project authors

//! Shift-invariant Maximal Overlap Discrete Wavelet Transform (`MODWT`) with Haar and Daubechies `db4`
//! quadrature mirror filters (Percival & Walden 2000).

use std::f64::consts::SQRT_2;

use serde::{Deserialize, Serialize};

use crate::linalg::{LinearAlgebraError, MathError};

/// Orthogonal wavelet filter family used by the Maximal Overlap Discrete Wavelet Transform (`MODWT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WaveletFilter {
    /// 2-tap Haar wavelet filter ($L = 2$).
    #[default]
    Haar,
    /// 4-tap Daubechies extremal-phase wavelet filter (`db4` / $D_4$, $L = 4$).
    Db4,
}

impl WaveletFilter {
    /// Returns the MODWT-rescaled scaling (low-pass) filter $\tilde{g} = g / \sqrt{2}$
    /// and wavelet (high-pass) filter $\tilde{h} = h / \sqrt{2}$.
    #[must_use]
    pub fn modwt_filters(self) -> (Vec<f64>, Vec<f64>) {
        match self {
            Self::Haar => (vec![0.5, 0.5], vec![0.5, -0.5]),
            Self::Db4 => {
                let s3 = 3.0_f64.sqrt();
                let denom = 4.0 * SQRT_2;
                let dwt_g = [
                    (1.0 + s3) / denom,
                    (3.0 + s3) / denom,
                    (3.0 - s3) / denom,
                    (1.0 - s3) / denom,
                ];
                let dwt_h = [dwt_g[3], -dwt_g[2], dwt_g[1], -dwt_g[0]];
                let inv_sqrt2 = 1.0 / SQRT_2;
                let g: Vec<f64> = dwt_g.iter().map(|&x| x * inv_sqrt2).collect();
                let h: Vec<f64> = dwt_h.iter().map(|&x| x * inv_sqrt2).collect();
                (g, h)
            }
        }
    }
}

/// Shift-invariant Maximal Overlap Discrete Wavelet Transform (`MODWT`) processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MODWT {
    /// Wavelet filter family (`Haar` or `Db4`).
    pub filter: WaveletFilter,
}

impl MODWT {
    /// Creates a `MODWT` transformer with the specified [`WaveletFilter`].
    #[must_use]
    pub const fn new(filter: WaveletFilter) -> Self {
        Self { filter }
    }

    /// Creates a `MODWT` transformer using the Haar filter.
    #[must_use]
    pub const fn haar() -> Self {
        Self {
            filter: WaveletFilter::Haar,
        }
    }

    /// Creates a `MODWT` transformer using the Daubechies `db4` filter.
    #[must_use]
    pub const fn db4() -> Self {
        Self {
            filter: WaveletFilter::Db4,
        }
    }

    /// Decomposes `signal` into `level` detail scales $W_1, \dots, W_{\text{level}}$ followed by
    /// the smooth approximation $V_{\text{level}}$ (total `level + 1` vectors, each of length `signal.len()`).
    pub fn decompose(&self, signal: &[f64], level: usize) -> Result<Vec<Vec<f64>>, MathError> {
        modwt_with_filter(signal, level, self.filter)
    }

    /// Reconstructs the time-domain signal from MODWT coefficients $[W_1, \dots, W_J, V_J]$.
    pub fn reconstruct(&self, coeffs: &[Vec<f64>]) -> Result<Vec<f64>, MathError> {
        imodwt_with_filter(coeffs, self.filter)
    }
}

/// Performs the forward Maximal Overlap Discrete Wavelet Transform (`MODWT`) up to `level` scales
/// using the default Haar QMF filter.
///
/// Returns `level + 1` coefficient vectors $[W_1, W_2, \dots, W_{\text{level}}, V_{\text{level}}]$,
/// each of length `signal.len()`, preserving total signal energy:
/// $\sum_{j=1}^J \|W_j\|_2^2 + \|V_J\|_2^2 = \|x\|_2^2$.
///
/// # Errors
/// Returns [`LinearAlgebraError::DimensionMismatch`] if `signal` is empty, `level == 0`,
/// `level` exceeds the maximum dyadic depth, or `signal` contains non-finite values.
pub fn modwt(signal: &[f64], level: usize) -> Result<Vec<Vec<f64>>, MathError> {
    modwt_with_filter(signal, level, WaveletFilter::Haar)
}

/// Performs the forward Maximal Overlap Discrete Wavelet Transform (`MODWT`) with an explicit [`WaveletFilter`].
///
/// # Errors
/// Returns [`LinearAlgebraError::DimensionMismatch`] if `signal` is empty, `level == 0`,
/// `level > 30`, or `signal` contains non-finite values.
pub fn modwt_with_filter(
    signal: &[f64],
    level: usize,
    filter: WaveletFilter,
) -> Result<Vec<Vec<f64>>, MathError> {
    let n = signal.len();
    if n == 0 || level == 0 || level > 30 {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "non-empty signal and 1 <= level <= 30".to_string(),
            actual: format!("len={n}, level={level}"),
        });
    }
    if signal.iter().any(|x| !x.is_finite()) {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "finite signal values".to_string(),
            actual: "non-finite value encountered".to_string(),
        });
    }

    let (g, h) = filter.modwt_filters();
    let l_len = g.len();
    let mut v_curr = signal.to_vec();
    let mut out = Vec::with_capacity(level + 1);

    for j in 1..=level {
        let step = 1usize << (j - 1);
        let mut w_j = vec![0.0; n];
        let mut v_next = vec![0.0; n];
        for t in 0..n {
            let mut sum_w = 0.0;
            let mut sum_v = 0.0;
            for l in 0..l_len {
                let offset = (l * step) % n;
                let idx = (t + n - offset) % n;
                let val = v_curr[idx];
                sum_w += h[l] * val;
                sum_v += g[l] * val;
            }
            w_j[t] = sum_w;
            v_next[t] = sum_v;
        }
        out.push(w_j);
        v_curr = v_next;
    }
    out.push(v_curr);
    Ok(out)
}

/// Performs the exact Inverse Maximal Overlap Discrete Wavelet Transform (`IMODWT`) from
/// coefficient vectors $[W_1, W_2, \dots, W_J, V_J]$ produced by [`modwt`].
///
/// # Errors
/// Returns [`LinearAlgebraError::DimensionMismatch`] if `coeffs.len() < 2`, any coefficient
/// vector is empty, or coefficient vectors have mismatched lengths.
pub fn imodwt(coeffs: &[Vec<f64>]) -> Result<Vec<f64>, MathError> {
    imodwt_with_filter(coeffs, WaveletFilter::Haar)
}

/// Performs the exact Inverse Maximal Overlap Discrete Wavelet Transform (`IMODWT`) using the
/// specified [`WaveletFilter`].
///
/// # Errors
/// Returns [`LinearAlgebraError::DimensionMismatch`] if `coeffs.len() < 2`, any coefficient
/// vector is empty, or coefficient vectors have mismatched lengths.
pub fn imodwt_with_filter(
    coeffs: &[Vec<f64>],
    filter: WaveletFilter,
) -> Result<Vec<f64>, MathError> {
    if coeffs.len() < 2 {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "at least 2 coefficient vectors [W_1, ..., W_J, V_J]".to_string(),
            actual: coeffs.len().to_string(),
        });
    }
    let n = coeffs[0].len();
    if n == 0 {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "non-empty coefficient vectors".to_string(),
            actual: "0".to_string(),
        });
    }
    for (idx, c) in coeffs.iter().enumerate() {
        if c.len() != n {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: format!("uniform length {n}"),
                actual: format!("coeffs[{idx}].len() = {}", c.len()),
            });
        }
    }

    let level = coeffs.len() - 1;
    let (g, h) = filter.modwt_filters();
    let l_len = g.len();
    let mut v_curr = coeffs[level].clone();

    for j in (1..=level).rev() {
        let step = 1usize << (j - 1);
        let w_j = &coeffs[j - 1];
        let mut v_prev = vec![0.0; n];
        for t in 0..n {
            let mut sum = 0.0;
            for l in 0..l_len {
                let idx = (t + (l * step) % n) % n;
                sum += h[l] * w_j[idx] + g[l] * v_curr[idx];
            }
            v_prev[t] = sum;
        }
        v_curr = v_prev;
    }

    Ok(v_curr)
}
