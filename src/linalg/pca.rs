// Copyright (c) 2026 the Sarita project authors

//! Principal Component Analysis (`PCAResult`, `pca_fit`) via sample covariance eigendecomposition.

use serde::{Deserialize, Serialize};

use super::eigen::eigh_symmetric;
use super::error::{LinearAlgebraError, MathError};
use super::matrix::Matrix;

/// Result of Principal Component Analysis (`pca_fit`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PCAResult {
    /// Principal axes in feature space (`n_components` $\times D$ matrix; row $i$ is component $i$).
    pub components: Matrix,
    /// Variance explained by each selected component ($\lambda_1 \ge \dots \ge \lambda_k$).
    pub explained_variance: Vec<f64>,
    /// Fraction of total variance explained by each selected component ($\sum \le 1.0$).
    pub explained_variance_ratio: Vec<f64>,
    /// Per-feature empirical mean vector of length $D$.
    pub mean: Vec<f64>,
}

impl PCAResult {
    /// Projects `data` ($N \times D$) onto the fitted principal components, returning an $N \times K$ score matrix.
    ///
    /// # Errors
    /// Returns [`LinearAlgebraError::DimensionMismatch`] if `data.columns != self.mean.len()`.
    pub fn transform(&self, data: &Matrix) -> Result<Matrix, MathError> {
        let d = self.mean.len();
        if data.columns != d {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: format!("{d} feature columns"),
                actual: data.columns.to_string(),
            });
        }
        let n = data.rows;
        let k = self.components.rows;
        let mut scores = vec![0.0; n * k];
        for i in 0..n {
            for c in 0..k {
                let mut dot = 0.0;
                for j in 0..d {
                    dot += (data[(i, j)] - self.mean[j]) * self.components[(c, j)];
                }
                scores[i * k + c] = dot;
            }
        }
        Ok(Matrix::new(n, k, scores))
    }
}

/// Fits Principal Component Analysis (PCA) on an $N \times D$ data matrix (`rows` = samples, `columns` = features).
///
/// Centers each feature column by its empirical mean, forms the unbiased sample covariance matrix
/// $C = \frac{1}{N - 1} X_c^T X_c$, and extracts the top `n_components` eigenvectors via [`eigh_symmetric`].
///
/// # Errors
/// Returns [`LinearAlgebraError::DimensionMismatch`] if `data.rows < 2`, `data.columns == 0`,
/// or `n_components == 0` or `n_components > data.columns`.
pub fn pca_fit(data: &Matrix, n_components: usize) -> Result<PCAResult, MathError> {
    let n = data.rows;
    let d = data.columns;
    if n < 2 || d == 0 {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "at least 2 samples and 1 feature (rows >= 2, columns >= 1)".to_string(),
            actual: format!("{n}x{d}"),
        });
    }
    if n_components == 0 || n_components > d {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: format!("1 <= n_components <= {d}"),
            actual: n_components.to_string(),
        });
    }

    let mut mean = vec![0.0; d];
    for i in 0..n {
        for j in 0..d {
            mean[j] += data[(i, j)];
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }

    let mut cov_data = vec![0.0; d * d];
    let denom = (n - 1) as f64;
    for p in 0..d {
        for q in p..d {
            let mut sum = 0.0;
            for i in 0..n {
                sum += (data[(i, p)] - mean[p]) * (data[(i, q)] - mean[q]);
            }
            let c_pq = sum / denom;
            cov_data[p * d + q] = c_pq;
            cov_data[q * d + p] = c_pq;
        }
    }

    let eig = eigh_symmetric(&Matrix::new(d, d, cov_data))?;
    let clamped_vars: Vec<f64> = eig.values.iter().map(|&v| v.max(0.0)).collect();
    let total_var: f64 = clamped_vars.iter().sum();

    let explained_variance: Vec<f64> = clamped_vars.iter().copied().take(n_components).collect();
    let explained_variance_ratio: Vec<f64> = explained_variance
        .iter()
        .map(|&v| {
            if total_var > 1e-15 {
                v / total_var
            } else {
                0.0
            }
        })
        .collect();

    let mut comp_data = vec![0.0; n_components * d];
    for comp_idx in 0..n_components {
        for feat_idx in 0..d {
            comp_data[comp_idx * d + feat_idx] = eig.vectors[(feat_idx, comp_idx)];
        }
    }

    Ok(PCAResult {
        components: Matrix::new(n_components, d, comp_data),
        explained_variance,
        explained_variance_ratio,
        mean,
    })
}
