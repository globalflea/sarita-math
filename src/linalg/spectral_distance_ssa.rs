// Copyright (c) 2026 the Sarita project authors
//
// spectral_distance_ssa.rs
// sarita_math::linalg
//
// Spectral Distance metrics (1D Wasserstein Earth-Mover's Distance, Itakura-Saito
// Log-Spectral Divergence, Cosine) and Singular Spectrum Analysis (SSA via Hankel
// trajectory embedding, Jacobi SVD, and anti-diagonal Hankel averaging).

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use super::spectral::{SpectralSignalProcessing, SpectralWindowKind};

/// Distance metric selector for `SpectralSignalProcessing::spectral_distance`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpectralDistanceMethod {
    /// 1D Earth-Mover's (Wasserstein) distance between cumulative spectral distributions.
    #[serde(rename = "Wasserstein")]
    Wasserstein,
    /// Scale-invariant Itakura-Saito log-spectral divergence.
    #[serde(rename = "ItakuraSaito")]
    ItakuraSaito,
    /// Angular cosine distance $1 - \frac{\langle P_A, P_B \rangle}{\|P_A\|\|P_B\|}$.
    #[serde(rename = "Cosine")]
    Cosine,
}

impl SpectralDistanceMethod {
    /// Returns all distance methods in canonical enumeration order.
    #[must_use]
    pub const fn all() -> [Self; 3] {
        [Self::Wasserstein, Self::ItakuraSaito, Self::Cosine]
    }
}

/// Singular Spectrum Analysis (SSA) decomposition result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingularSpectrumDecomposition {
    /// Singular values ordered from largest to smallest.
    pub singular_values: Vec<f64>,
    /// Percentage of total variance explained by each singular value.
    pub explained_variance_pct: Vec<f64>,
    /// Reconstructed primary trend component ($RC_1$).
    pub trend_component: Vec<f64>,
    /// Reconstructed sum of oscillatory components ($RC_2 \dots RC_k$).
    pub oscillatory_component: Vec<f64>,
    /// Sum of trend and oscillatory components ($RC_1 + \dots + RC_k$).
    pub reconstructed_series: Vec<f64>,
}

impl SpectralSignalProcessing {
    /// Computes spectral distance and normalized $[0, 100]\%$ similarity between two signals.
    #[must_use]
    pub fn spectral_distance(
        series_a: &[f64],
        series_b: &[f64],
        method: SpectralDistanceMethod,
    ) -> (f64, f64) {
        let psd_a: Vec<f64> = Self::periodogram_array(series_a, SpectralWindowKind::Hann)
            .into_iter()
            .skip(1)
            .take(64)
            .collect();
        let psd_b: Vec<f64> = Self::periodogram_array(series_b, SpectralWindowKind::Hann)
            .into_iter()
            .skip(1)
            .take(64)
            .collect();
        Self::spectral_distance_from_psd(&psd_a, &psd_b, method)
    }

    /// Computes spectral distance and $[0, 100]\%$ similarity directly from two one-sided PSD arrays.
    #[must_use]
    pub fn spectral_distance_from_psd(
        psd_a: &[f64],
        psd_b: &[f64],
        method: SpectralDistanceMethod,
    ) -> (f64, f64) {
        let m = psd_a.len().min(psd_b.len());
        if m < 2 {
            return (1.0, 0.0);
        }

        let sum_a = psd_a.iter().take(m).sum::<f64>().max(1e-12);
        let sum_b = psd_b.iter().take(m).sum::<f64>().max(1e-12);
        let p_a: Vec<f64> = psd_a
            .iter()
            .take(m)
            .map(|&v| (v / sum_a).max(1e-9))
            .collect();
        let p_b: Vec<f64> = psd_b
            .iter()
            .take(m)
            .map(|&v| (v / sum_b).max(1e-9))
            .collect();

        match method {
            SpectralDistanceMethod::Wasserstein => {
                let (mut cdf_a, mut cdf_b, mut l1_diff) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    cdf_a += p_a[i];
                    cdf_b += p_b[i];
                    l1_diff += (cdf_a - cdf_b).abs();
                }
                let norm_dist = (l1_diff / ((m - 1).max(1) as f64)).min(1.0);
                let sim_pct = ((1.0 - norm_dist.powf(0.65)) * 100.0).clamp(0.0, 100.0);
                (norm_dist, sim_pct)
            }
            SpectralDistanceMethod::ItakuraSaito => {
                let mut is_sum = 0.0;
                for i in 0..m {
                    let ratio = p_a[i] / p_b[i];
                    is_sum += ratio - ratio.ln() - 1.0;
                }
                let mean_is = (is_sum / (m as f64)).max(0.0);
                let sim_pct = ((-0.35 * mean_is).exp() * 100.0).clamp(0.0, 100.0);
                (mean_is, sim_pct)
            }
            SpectralDistanceMethod::Cosine => {
                let (mut dot, mut norm_a, mut norm_b) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    dot += p_a[i] * p_b[i];
                    norm_a += p_a[i] * p_a[i];
                    norm_b += p_b[i] * p_b[i];
                }
                let cos_sim = if norm_a > 0.0 && norm_b > 0.0 {
                    (dot / (norm_a * norm_b).sqrt()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (1.0 - cos_sim, cos_sim * 100.0)
            }
        }
    }

    /// Performs Singular Spectrum Analysis (`SingularSpectrumAnalysis[list, windowL, kComponents]`):
    /// embeds `signal` into an $L \times K$ Hankel trajectory matrix, computes the eigendecomposition
    /// of $\mathbf{C} = \mathbf{X}\mathbf{X}^\top$, and reconstructs $RC_1 \dots RC_k$ via anti-diagonal averaging.
    #[must_use]
    pub fn singular_spectrum_analysis(
        signal: &[f64],
        window_length: usize,
        total_components: usize,
    ) -> SingularSpectrumDecomposition {
        let n = signal.len();
        if n < 6 {
            return SingularSpectrumDecomposition {
                singular_values: vec![],
                explained_variance_pct: vec![],
                trend_component: signal.to_vec(),
                oscillatory_component: vec![0.0; n],
                reconstructed_series: signal.to_vec(),
            };
        }

        let l = window_length.min(n / 2).max(2);
        let k_cols = n - l + 1;
        let r_count = total_components.min(l).max(1);

        let mut cov = vec![vec![0.0; l]; l];
        for i in 0..l {
            for j in i..l {
                let sum: f64 = (0..k_cols)
                    .map(|col| signal[i + col] * signal[j + col])
                    .sum();
                cov[i][j] = sum;
                cov[j][i] = sum;
            }
        }

        let (eig_vals, eig_vecs) = Self::jacobi_symmetric_eigen_ssa(&cov);
        let total_energy = eig_vals.iter().map(|&v| v.max(0.0)).sum::<f64>().max(1e-12);
        let sigmas: Vec<f64> = eig_vals.iter().map(|&v| v.max(0.0).sqrt()).collect();
        let var_pct: Vec<f64> = eig_vals
            .iter()
            .map(|&v| v.max(0.0) / total_energy * 100.0)
            .collect();

        let mut elementary_series: Vec<Vec<f64>> = Vec::with_capacity(r_count);
        for u in eig_vecs.iter().take(r_count) {
            let proj: Vec<f64> = (0..k_cols)
                .map(|col| (0..l).map(|i| u[i] * signal[i + col]).sum())
                .collect();
            let mut rc = vec![0.0; n];
            let mut counts = vec![0usize; n];
            for i in 0..l {
                for (col, &proj_col) in proj.iter().enumerate() {
                    rc[i + col] += u[i] * proj_col;
                    counts[i + col] += 1;
                }
            }
            for t in 0..n {
                if counts[t] > 0 {
                    rc[t] /= counts[t] as f64;
                }
            }
            elementary_series.push(rc);
        }

        let trend = elementary_series
            .first()
            .cloned()
            .unwrap_or_else(|| signal.to_vec());
        let mut osc = vec![0.0; n];
        for series in elementary_series.iter().skip(1) {
            for t in 0..n {
                osc[t] += series[t];
            }
        }
        let recon: Vec<f64> = (0..n).map(|t| trend[t] + osc[t]).collect();

        SingularSpectrumDecomposition {
            singular_values: sigmas,
            explained_variance_pct: var_pct,
            trend_component: trend,
            oscillatory_component: osc,
            reconstructed_series: recon,
        }
    }

    fn jacobi_symmetric_eigen_ssa(matrix: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = matrix.len();
        let mut a = matrix.to_vec();
        let mut v = vec![vec![0.0; n]; n];
        for (i, row) in v.iter_mut().enumerate() {
            row[i] = 1.0;
        }

        // Cyclic Jacobi: full sweeps over all (p, q) pairs until the off-diagonal Frobenius
        // norm is negligible relative to the whole matrix (scale-invariant stopping rule).
        let total_sq: f64 = a.iter().flatten().map(|v| v * v).sum();
        for _sweep in 0..100 {
            let off_sq: f64 = (0..n)
                .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
                .map(|(i, j)| 2.0 * a[i][j] * a[i][j])
                .sum();
            if off_sq <= 1e-30 * total_sq || total_sq == 0.0 {
                break;
            }
            for p in 0..n {
                for q in (p + 1)..n {
                    Self::jacobi_rotate(&mut a, &mut v, p, q);
                }
            }
        }
        let raw_vals: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            raw_vals[j]
                .partial_cmp(&raw_vals[i])
                .unwrap_or(Ordering::Equal)
        });
        let sorted_vals = order.iter().map(|&idx| raw_vals[idx]).collect();
        let sorted_vecs = order
            .iter()
            .map(|&col| (0..n).map(|r| v[r][col]).collect())
            .collect();
        (sorted_vals, sorted_vecs)
    }

    /// Applies one Jacobi rotation zeroing `a[p][q]` and accumulates it into `v`.
    fn jacobi_rotate(a: &mut [Vec<f64>], v: &mut [Vec<f64>], p: usize, q: usize) {
        let (app, aqq, apq) = (a[p][p], a[q][q], a[p][q]);
        if apq == 0.0 {
            return;
        }
        let tau = (aqq - app) / (2.0 * apq);
        let t = tau.signum() / (tau.abs() + tau.mul_add(tau, 1.0).sqrt());
        let c = 1.0 / t.mul_add(t, 1.0).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..a.len() {
            if k != p && k != q {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
        for row in v.iter_mut() {
            let (vkp, vkq) = (row[p], row[q]);
            row[p] = c * vkp - s * vkq;
            row[q] = s * vkp + c * vkq;
        }
    }
}
