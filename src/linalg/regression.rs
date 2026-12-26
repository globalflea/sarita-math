// Copyright (c) 2026 the Sarita project authors

//! Ordinary Least Squares (`OLSResult`, `ols_fit`) and Principal Component Analysis (`PCAResult`, `pca_fit`).

use serde::{Deserialize, Serialize};

use super::error::{LinearAlgebraError, MathError};
use super::matrix::Matrix;
use super::svd::svd;

pub use super::pca::{PCAResult, pca_fit};

/// Ordinary Least Squares (OLS) linear regression fit result ($\min_\beta \|X \beta - y\|_2^2$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OLSResult {
    /// Fitted parameter vector $\hat{\beta}$ of length $P$ (`x.columns`).
    pub coefficients: Vec<f64>,
    /// Residual vector $r = y - X\hat{\beta}$ of length $N$ (`x.rows`).
    pub residuals: Vec<f64>,
    /// Coefficient of determination $R^2 = 1 - \text{SS}_{\text{res}} / \text{SS}_{\text{tot}} \in [0, 1]$.
    pub r_squared: f64,
}

impl OLSResult {
    /// Predicts response values $\hat{y} = X \hat{\beta}$ for a design matrix `x`.
    ///
    /// # Errors
    /// Returns [`LinearAlgebraError::DimensionMismatch`] if `x.columns != self.coefficients.len()`.
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>, MathError> {
        if x.columns != self.coefficients.len() {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: self.coefficients.len().to_string(),
                actual: x.columns.to_string(),
            });
        }
        let mut y_hat = vec![0.0; x.rows];
        for (i, pred) in y_hat.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, &beta_j) in self.coefficients.iter().enumerate() {
                sum += x[(i, j)] * beta_j;
            }
            *pred = sum;
        }
        Ok(y_hat)
    }
}

/// Fits an Ordinary Least Squares (OLS) linear model $\min_\beta \|X \beta - y\|_2^2$ via thin SVD.
///
/// Uses the SVD pseudoinverse projection, so rank-deficient design matrices degrade gracefully
/// to the minimum-norm least-squares solution.
///
/// # Errors
/// Returns [`LinearAlgebraError::DimensionMismatch`] if `x` is empty, `x.rows != y.len()`,
/// or `y` contains non-finite values.
pub fn ols_fit(x: &Matrix, y: &[f64]) -> Result<OLSResult, MathError> {
    let n = x.rows;
    let p = x.columns;
    if n == 0 || p == 0 || y.len() != n {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: format!("non-empty design matrix with rows == y.len() ({})", y.len()),
            actual: format!("{n}x{p} vs {}", y.len()),
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "finite response vector y".to_string(),
            actual: "non-finite entry encountered".to_string(),
        });
    }

    let svd_res = svd(x)?;
    let k = svd_res.s.len();
    let s_max = svd_res.s.first().copied().unwrap_or(0.0);
    let cutoff = (n.max(p) as f64) * f64::EPSILON * s_max;

    let mut coefficients = vec![0.0; p];
    for l in 0..k {
        let sigma = svd_res.s[l];
        if sigma > cutoff {
            let mut ut_y = 0.0;
            for (i, &yi) in y.iter().enumerate() {
                ut_y += svd_res.u[(i, l)] * yi;
            }
            let weight = ut_y / sigma;
            for (j, coeff) in coefficients.iter_mut().enumerate() {
                *coeff += weight * svd_res.vt[(l, j)];
            }
        }
    }

    let mut residuals = vec![0.0; n];
    let mut ss_res = 0.0;
    for i in 0..n {
        let mut y_hat = 0.0;
        for (j, &beta_j) in coefficients.iter().enumerate() {
            y_hat += x[(i, j)] * beta_j;
        }
        let r = y[i] - y_hat;
        residuals[i] = r;
        ss_res += r * r;
    }

    let y_mean = y.iter().sum::<f64>() / (n as f64);
    let ss_tot: f64 = y
        .iter()
        .map(|&yi| {
            let d = yi - y_mean;
            d * d
        })
        .sum();
    let r_squared = if ss_tot > 1e-15 {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    } else if ss_res <= 1e-15 {
        1.0
    } else {
        0.0
    };

    Ok(OLSResult {
        coefficients,
        residuals,
        r_squared,
    })
}
