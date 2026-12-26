// Copyright (c) 2026 the Sarita project authors
//
// orthogonal.rs
// sarita_math::linalg
//
// Orthonormal real transforms: O(N log N) DCT-II / DCT-III (Makhoul's FFT reordering),
// DST-II, and the multi-level orthonormal Haar discrete wavelet transform with exact inverse.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use serde::{Deserialize, Serialize};

use super::error::LinearAlgebraError;
use super::fft::FourierAnalysis;

/// Multi-level Haar wavelet decomposition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HaarWaveletDecomposition {
    /// Coarsest approximation (scaling) coefficients, length `n / 2^levels`.
    pub approximation: Vec<f64>,
    /// Detail (wavelet) coefficients per level, finest first: `details[0]` has length `n / 2`.
    pub details: Vec<Vec<f64>>,
}

/// Orthonormal discrete cosine / sine transforms and the Haar discrete wavelet transform.
///
/// All transforms are orthonormal (energy-preserving), so `dct_iii(dct_ii(x)) == x` and
/// `haar_inverse(haar_forward(x)) == x` up to rounding.
#[derive(Debug, Clone, Copy)]
pub struct OrthogonalTransforms;

impl OrthogonalTransforms {
    /// Orthonormal DCT-II: $X_k = \alpha_k \sum_n x_n \cos\!\big(\tfrac{\pi k (2n+1)}{2N}\big)$,
    /// $\alpha_0 = \sqrt{1/N}$, $\alpha_{k>0} = \sqrt{2/N}$. $O(N \log N)$ for any $N$.
    #[must_use]
    pub fn dct_ii(signal: &[f64]) -> Vec<f64> {
        let n = signal.len();
        if n == 0 {
            return vec![];
        }
        // Makhoul reordering: even samples ascending, then odd samples descending.
        let mut v = vec![0.0; n];
        for (k, slot) in (0..n.div_ceil(2)).zip(v.iter_mut()) {
            *slot = signal[2 * k];
        }
        for k in 0..n / 2 {
            v[n - 1 - k] = signal[2 * k + 1];
        }
        let (vr, vi) = FourierAnalysis::forward(&v, &[]);
        let (a0, ak) = ((1.0 / n as f64).sqrt(), (2.0 / n as f64).sqrt());
        (0..n)
            .map(|k| {
                let theta = -PI * (k as f64) / (2.0 * n as f64);
                let c = vr[k] * theta.cos() - vi[k] * theta.sin();
                c * if k == 0 { a0 } else { ak }
            })
            .collect()
    }

    /// Orthonormal DCT-III, the exact inverse of [`dct_ii`](Self::dct_ii). $O(N \log N)$.
    #[must_use]
    pub fn dct_iii(coefficients: &[f64]) -> Vec<f64> {
        let n = coefficients.len();
        if n == 0 {
            return vec![];
        }
        let (a0, ak) = ((1.0 / n as f64).sqrt(), (2.0 / n as f64).sqrt());
        // Undo the orthonormal scaling to get unnormalized DCT-II values C_k.
        let c: Vec<f64> = coefficients
            .iter()
            .enumerate()
            .map(|(k, &y)| y / if k == 0 { a0 } else { ak })
            .collect();
        // V_k = e^{iπk/2N} (C_k - i C_{N-k}), C_N = 0; v = IFFT(V) is real.
        let (mut vr, mut vi) = (vec![0.0; n], vec![0.0; n]);
        for k in 0..n {
            let c_rev = if k == 0 { 0.0 } else { c[n - k] };
            let theta = PI * (k as f64) / (2.0 * n as f64);
            let (cos, sin) = (theta.cos(), theta.sin());
            vr[k] = c[k] * cos + c_rev * sin;
            vi[k] = c[k] * sin - c_rev * cos;
        }
        let (v, _) = FourierAnalysis::inverse(&vr, &vi);
        let mut x = vec![0.0; n];
        for k in 0..n.div_ceil(2) {
            x[2 * k] = v[k];
        }
        for k in 0..n / 2 {
            x[2 * k + 1] = v[n - 1 - k];
        }
        x
    }

    /// Orthonormal DST-II: $S_k = \beta_k \sum_n x_n \sin\!\big(\tfrac{\pi (k+1)(2n+1)}{2N}\big)$ for
    /// $k = 0..N-1$, $\beta_{N-1} = \sqrt{1/N}$, otherwise $\sqrt{2/N}$.
    ///
    /// Uses $\sin(\pi k(2n+1)/2N) = (-1)^n \cos(\pi (N-k)(2n+1)/2N)$, i.e. a reversed DCT-II of the
    /// sign-alternated input. $O(N \log N)$.
    #[must_use]
    pub fn dst_ii(signal: &[f64]) -> Vec<f64> {
        let alternated: Vec<f64> = signal
            .iter()
            .enumerate()
            .map(|(i, &x)| if i % 2 == 0 { x } else { -x })
            .collect();
        let mut out = Self::dct_ii(&alternated);
        out.reverse();
        out
    }

    /// Forward multi-level orthonormal Haar DWT:
    /// $a_i = (x_{2i} + x_{2i+1})/\sqrt2$, $d_i = (x_{2i} - x_{2i+1})/\sqrt2$, repeated on $a$.
    ///
    /// # Errors
    /// Returns [`LinearAlgebraError::DimensionMismatch`] if `levels == 0`, the signal is empty,
    /// or its length is not divisible by $2^{\text{levels}}$.
    pub fn haar_forward(
        signal: &[f64],
        levels: usize,
    ) -> Result<HaarWaveletDecomposition, LinearAlgebraError> {
        let n = signal.len();
        let divisor = u32::try_from(levels)
            .ok()
            .and_then(|l| 1usize.checked_shl(l))
            .filter(|d| levels > 0 && n > 0 && n % d == 0);
        if divisor.is_none() {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: format!("non-empty length divisible by 2^{levels} (levels >= 1)"),
                actual: n.to_string(),
            });
        }
        let mut approx = signal.to_vec();
        let mut details = Vec::with_capacity(levels);
        for _ in 0..levels {
            let half = approx.len() / 2;
            let (mut a, mut d) = (Vec::with_capacity(half), Vec::with_capacity(half));
            for pair in approx.chunks_exact(2) {
                a.push((pair[0] + pair[1]) * FRAC_1_SQRT_2);
                d.push((pair[0] - pair[1]) * FRAC_1_SQRT_2);
            }
            details.push(d);
            approx = a;
        }
        Ok(HaarWaveletDecomposition {
            approximation: approx,
            details,
        })
    }

    /// Inverse multi-level Haar DWT, reconstructing the signal from [`haar_forward`](Self::haar_forward).
    ///
    /// # Errors
    /// Returns [`LinearAlgebraError::DimensionMismatch`] if detail lengths do not halve consistently
    /// from finest to coarsest relative to the approximation.
    pub fn haar_inverse(
        decomposition: &HaarWaveletDecomposition,
    ) -> Result<Vec<f64>, LinearAlgebraError> {
        let mut approx = decomposition.approximation.clone();
        for d in decomposition.details.iter().rev() {
            if d.len() != approx.len() {
                return Err(LinearAlgebraError::DimensionMismatch {
                    expected: approx.len().to_string(),
                    actual: d.len().to_string(),
                });
            }
            let mut next = Vec::with_capacity(2 * d.len());
            for (&a, &di) in approx.iter().zip(d) {
                next.push((a + di) * FRAC_1_SQRT_2);
                next.push((a - di) * FRAC_1_SQRT_2);
            }
            approx = next;
        }
        Ok(approx)
    }
}
