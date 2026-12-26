// Copyright (c) 2026 the Sarita project authors

//! Symmetric eigendecomposition ($A = V \operatorname{diag}(\lambda) V^T$) via cyclic Jacobi rotations.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use super::error::{LinearAlgebraError, MathError};
use super::matrix::Matrix;

/// Result of a real symmetric eigendecomposition ($A = V \operatorname{diag}(\lambda) V^T$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EigenResult {
    /// Real eigenvalues sorted in descending order ($\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n$).
    pub values: Vec<f64>,
    /// Orthogonal matrix $V$ ($N \times N$) whose column $j$ is the unit eigenvector for `values[j]`.
    pub vectors: Matrix,
}

impl EigenResult {
    /// Reconstructs the original symmetric matrix $V \operatorname{diag}(\lambda) V^T$.
    #[must_use]
    pub fn reconstruct(&self) -> Matrix {
        let n = self.values.len();
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for (k, &lambda) in self.values.iter().enumerate() {
                    sum += self.vectors[(i, k)] * lambda * self.vectors[(j, k)];
                }
                data[i * n + j] = sum;
            }
        }
        Matrix::new(n, n, data)
    }
}

/// Computes the real eigenvalues and orthogonal eigenvectors of a symmetric square matrix $A$
/// using scale-invariant cyclic Jacobi sweeps (`REF-BUG-MATH-014`).
///
/// Eigenvalues are returned in descending order ($\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n$),
/// and column $j$ of `vectors` is the unit eigenvector corresponding to `values[j]`.
///
/// # Errors
/// Returns [`LinearAlgebraError::NonSquareMatrix`] if `a` is not square, or
/// [`LinearAlgebraError::DimensionMismatch`] if `a` is empty or asymmetric.
pub fn eigh_symmetric(a: &Matrix) -> Result<EigenResult, MathError> {
    let n = validate_symmetric(a)?;

    let mut work: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| f64::midpoint(a[(i, j)], a[(j, i)]))
                .collect()
        })
        .collect();
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let total_sq: f64 = work.iter().flatten().map(|x| x * x).sum();
    let mut converged = total_sq == 0.0 || n == 1;
    for _sweep in 0..100 {
        let off_sq: f64 = (0..n)
            .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
            .map(|(i, j)| 2.0 * work[i][j] * work[i][j])
            .sum();
        if off_sq <= 1e-30 * total_sq || total_sq == 0.0 {
            converged = true;
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                jacobi_rotate(&mut work, &mut v, p, q);
            }
        }
    }

    if !converged {
        let off_sq: f64 = (0..n)
            .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
            .map(|(i, j)| 2.0 * work[i][j] * work[i][j])
            .sum();
        if off_sq > 1e-20 * total_sq.max(1.0) {
            return Err(LinearAlgebraError::ConvergenceFailed {
                reason: "Jacobi symmetric eigensolver did not converge within 100 sweeps"
                    .to_string(),
            });
        }
    }

    let raw_vals: Vec<f64> = (0..n).map(|i| work[i][i]).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        raw_vals[j]
            .partial_cmp(&raw_vals[i])
            .unwrap_or(Ordering::Equal)
    });

    let values: Vec<f64> = order.iter().map(|&idx| raw_vals[idx]).collect();
    let mut vec_data = vec![0.0; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        // Canonicalize eigenvector sign so the largest-magnitude component is positive.
        let mut max_abs = 0.0;
        let mut sign = 1.0;
        for row in &v {
            let val = row[old_col];
            if val.abs() > max_abs {
                max_abs = val.abs();
                sign = if val < 0.0 { -1.0 } else { 1.0 };
            }
        }
        for r in 0..n {
            vec_data[r * n + new_col] = v[r][old_col] * sign;
        }
    }

    Ok(EigenResult {
        values,
        vectors: Matrix::new(n, n, vec_data),
    })
}

fn validate_symmetric(a: &Matrix) -> Result<usize, MathError> {
    if !a.is_square() {
        return Err(LinearAlgebraError::NonSquareMatrix {
            rows: a.rows,
            columns: a.columns,
        });
    }
    let n = a.rows;
    if n == 0 {
        return Err(LinearAlgebraError::DimensionMismatch {
            expected: "non-empty square matrix".to_string(),
            actual: "0x0".to_string(),
        });
    }
    for i in 0..n {
        if !a[(i, i)].is_finite() {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: "finite matrix entries".to_string(),
                actual: format!("A[{i},{i}] = {}", a[(i, i)]),
            });
        }
        for j in (i + 1)..n {
            let (a_ij, a_ji) = (a[(i, j)], a[(j, i)]);
            if !a_ij.is_finite() || !a_ji.is_finite() {
                return Err(LinearAlgebraError::DimensionMismatch {
                    expected: "finite matrix entries".to_string(),
                    actual: format!("A[{i},{j}] = {a_ij}, A[{j},{i}] = {a_ji}"),
                });
            }
            let scale = a_ij.abs().max(a_ji.abs()).max(1.0);
            if (a_ij - a_ji).abs() > 1e-10 * scale {
                return Err(LinearAlgebraError::DimensionMismatch {
                    expected: "symmetric matrix (A == A^T)".to_string(),
                    actual: format!("A[{i},{j}] = {a_ij} != A[{j},{i}] = {a_ji}"),
                });
            }
        }
    }
    Ok(n)
}

fn jacobi_rotate(a: &mut [Vec<f64>], v: &mut [Vec<f64>], p: usize, q: usize) {
    let (app, aqq, apq) = (a[p][p], a[q][q], a[p][q]);
    if apq == 0.0 {
        return;
    }
    let tau = (aqq - app) / (2.0 * apq);
    let sign = if tau >= 0.0 { 1.0 } else { -1.0 };
    let t = sign / (tau.abs() + tau.mul_add(tau, 1.0).sqrt());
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
