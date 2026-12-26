// Copyright (c) 2026 the Sarita project authors

//! Thin Singular Value Decomposition ($A = U \operatorname{diag}(s) V^T$), numerical rank,
//! 2-norm condition number, and Moore–Penrose pseudoinverse via one-sided Hestenes–Jacobi SVD.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use super::error::{LinearAlgebraError, MathError};
use super::matrix::Matrix;

/// Thin Singular Value Decomposition result ($A = U \operatorname{diag}(s) V^T$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SVDResult {
    /// Left singular vectors $U$ ($M \times K$, with $K = \min(M, N)$).
    pub u: Matrix,
    /// Non-negative singular values sorted in descending order ($s_1 \ge \dots \ge s_K \ge 0$).
    pub s: Vec<f64>,
    /// Transposed right singular vectors $V^T$ ($K \times N$).
    pub vt: Matrix,
}

impl SVDResult {
    /// Reconstructs the matrix $U \operatorname{diag}(s) V^T$.
    #[must_use]
    pub fn reconstruct(&self) -> Matrix {
        let (m, k, n) = (self.u.rows, self.s.len(), self.vt.columns);
        let mut data = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                data[i * n + j] = (0..k)
                    .map(|l| self.u[(i, l)] * self.s[l] * self.vt[(l, j)])
                    .sum();
            }
        }
        Matrix::new(m, n, data)
    }
}

/// Computes the thin Singular Value Decomposition ($A = U \operatorname{diag}(s) V^T$) of an $M \times N$ matrix.
///
/// # Errors
/// Returns [`LinearAlgebraError::DimensionMismatch`] if `a` is empty or contains non-finite entries,
/// or [`LinearAlgebraError::ConvergenceFailed`] if Jacobi sweeps fail to converge.
pub fn svd(a: &Matrix) -> Result<SVDResult, MathError> {
    if a.rows == 0 || a.columns == 0 {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "non-empty matrix (rows > 0 && columns > 0)".to_string(),
            actual: format!("{}x{}", a.rows, a.columns),
        });
    }
    if a.as_slice().iter().any(|x| !x.is_finite()) {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "finite matrix entries".to_string(),
            actual: "non-finite entry encountered".to_string(),
        });
    }
    if a.rows < a.columns {
        let svd_at = svd_tall(&a.transposed())?;
        return Ok(SVDResult {
            u: svd_at.vt.transposed(),
            s: svd_at.s,
            vt: svd_at.u.transposed(),
        });
    }
    svd_tall(a)
}

fn svd_tall(a: &Matrix) -> Result<SVDResult, MathError> {
    let (m, n) = (a.rows, a.columns);
    let mut w_cols: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..m).map(|i| a[(i, j)]).collect())
        .collect();
    let mut v_cols: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let mut col = vec![0.0; n];
            col[j] = 1.0;
            col
        })
        .collect();

    let frob_sq: f64 = a.as_slice().iter().map(|x| x * x).sum();
    let col_zero_sq = 1e-30 * frob_sq;
    let mut converged = n <= 1 || frob_sq == 0.0;
    for _sweep in 0..100 {
        if converged || jacobi_svd_sweep(m, n, col_zero_sq, &mut w_cols, &mut v_cols) <= 1e-14 {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(LinearAlgebraError::ConvergenceFailed {
            reason: "One-sided Jacobi SVD did not converge within 100 sweeps".to_string(),
        });
    }
    Ok(assemble_svd_result(m, n, &w_cols, &v_cols))
}

fn jacobi_svd_sweep(
    m: usize,
    n: usize,
    col_zero_sq: f64,
    w_cols: &mut [Vec<f64>],
    v_cols: &mut [Vec<f64>],
) -> f64 {
    let mut max_rel_off = 0.0_f64;
    for p in 0..n {
        for q in (p + 1)..n {
            let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
            for i in 0..m {
                let (wp, wq) = (w_cols[p][i], w_cols[q][i]);
                alpha += wp * wp;
                beta += wq * wq;
                gamma += wp * wq;
            }
            let denom = (alpha * beta).sqrt();
            if alpha > col_zero_sq && beta > col_zero_sq && denom > 0.0 {
                max_rel_off = max_rel_off.max(gamma.abs() / denom);
                if gamma.abs() > 1e-15 * denom {
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let sign = if zeta >= 0.0 { 1.0 } else { -1.0 };
                    let t = sign / (zeta.abs() + zeta.mul_add(zeta, 1.0).sqrt());
                    let c = 1.0 / t.mul_add(t, 1.0).sqrt();
                    let s = c * t;
                    for i in 0..m {
                        let (wp, wq) = (w_cols[p][i], w_cols[q][i]);
                        w_cols[p][i] = c * wp - s * wq;
                        w_cols[q][i] = s * wp + c * wq;
                    }
                    for i in 0..n {
                        let (vp, vq) = (v_cols[p][i], v_cols[q][i]);
                        v_cols[p][i] = c * vp - s * vq;
                        v_cols[q][i] = s * vp + c * vq;
                    }
                }
            }
        }
    }
    max_rel_off
}

fn assemble_svd_result(m: usize, n: usize, w_cols: &[Vec<f64>], v_cols: &[Vec<f64>]) -> SVDResult {
    let raw_s: Vec<f64> = w_cols
        .iter()
        .map(|col| col.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| raw_s[j].partial_cmp(&raw_s[i]).unwrap_or(Ordering::Equal));

    let s: Vec<f64> = order.iter().map(|&idx| raw_s[idx]).collect();
    let tol = 1e-15 * s.first().copied().unwrap_or(0.0).max(1.0);
    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut vt_rows: Vec<Vec<f64>> = Vec::with_capacity(n);

    for &idx in &order {
        let sigma = raw_s[idx];
        let mut v_col = v_cols[idx].clone();
        if sigma > tol {
            let mut u_col: Vec<f64> = w_cols[idx].iter().map(|&x| x / sigma).collect();
            let dominant = u_col
                .iter()
                .copied()
                .max_by(|a, b| a.abs().partial_cmp(&b.abs()).unwrap_or(Ordering::Equal))
                .unwrap_or(1.0);
            if dominant < 0.0 {
                for x in &mut u_col {
                    *x = -*x;
                }
                for x in &mut v_col {
                    *x = -*x;
                }
            }
            u_cols.push(u_col);
        } else {
            u_cols.push(complete_orthonormal_column(m, &u_cols));
        }
        vt_rows.push(v_col);
    }

    let mut u_data = vec![0.0; m * n];
    for r in 0..m {
        for c in 0..n {
            u_data[r * n + c] = u_cols[c][r];
        }
    }
    let mut vt_data = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            vt_data[r * n + c] = vt_rows[r][c];
        }
    }
    SVDResult {
        u: Matrix::new(m, n, u_data),
        s,
        vt: Matrix::new(n, n, vt_data),
    }
}

fn complete_orthonormal_column(m: usize, existing: &[Vec<f64>]) -> Vec<f64> {
    let mut best_vec = vec![0.0; m];
    let mut best_norm = -1.0;
    for basis_idx in 0..m {
        let mut cand = vec![0.0; m];
        cand[basis_idx] = 1.0;
        for _pass in 0..2 {
            for col in existing {
                let dot: f64 = cand.iter().zip(col.iter()).map(|(a, b)| a * b).sum();
                for (c, &u) in cand.iter_mut().zip(col.iter()) {
                    *c -= dot * u;
                }
            }
        }
        let norm = cand.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > best_norm {
            best_norm = norm;
            best_vec = cand;
            if norm > 0.5 {
                break;
            }
        }
    }
    if best_norm > 0.0 {
        for x in &mut best_vec {
            *x /= best_norm;
        }
    }
    best_vec
}

/// Computes the numerical rank of matrix `a`, counting singular values strictly exceeding `tol`.
pub fn rank(a: &Matrix, tol: f64) -> Result<usize, MathError> {
    if tol.is_nan() || tol < 0.0 {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "tol >= 0.0".to_string(),
            actual: tol.to_string(),
        });
    }
    let res = svd(a)?;
    let s_max = res.s.first().copied().unwrap_or(0.0);
    let threshold = if tol > 0.0 {
        tol
    } else {
        (a.rows.max(a.columns) as f64) * f64::EPSILON * s_max
    };
    Ok(res.s.iter().filter(|&&sigma| sigma > threshold).count())
}

/// Computes the 2-norm condition number $\kappa_2(A) = \sigma_{\max}(A) / \sigma_{\min}(A)$.
pub fn cond(a: &Matrix) -> Result<f64, MathError> {
    let res = svd(a)?;
    let s_max = res.s.first().copied().unwrap_or(0.0);
    let s_min = res.s.last().copied().unwrap_or(0.0);
    if s_max == 0.0 || s_min <= 1e-15 * s_max {
        Ok(f64::INFINITY)
    } else {
        Ok(s_max / s_min)
    }
}

/// Computes the Moore–Penrose pseudoinverse $A^+ = V \Sigma^+ U^T$ of an $M \times N$ matrix.
pub fn pinv(a: &Matrix, rcond: Option<f64>) -> Result<Matrix, MathError> {
    let rel_tol = rcond.unwrap_or_else(|| (a.rows.max(a.columns) as f64) * f64::EPSILON);
    if !rel_tol.is_finite() || rel_tol < 0.0 {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "finite rcond >= 0.0".to_string(),
            actual: rel_tol.to_string(),
        });
    }
    let res = svd(a)?;
    let (m, n, k) = (a.rows, a.columns, res.s.len());
    let cutoff = rel_tol * res.s.first().copied().unwrap_or(0.0);
    let mut out = vec![0.0; n * m];
    for l in 0..k {
        let sigma = res.s[l];
        if sigma > cutoff {
            let inv_s = 1.0 / sigma;
            for i in 0..n {
                let v_il = res.vt[(l, i)] * inv_s;
                for j in 0..m {
                    out[i * m + j] += v_il * res.u[(j, l)];
                }
            }
        }
    }
    Ok(Matrix::new(n, m, out))
}
