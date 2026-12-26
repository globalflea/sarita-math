// Copyright (c) 2026 the Sarita project authors

use super::error::LinearAlgebraError;
use super::matrix::Matrix;
use super::vector::Vector;

/// QR decomposition of a rectangular matrix ($A = Q R$).
///
/// Decomposes an $M \times N$ matrix ($M \ge N$) into an orthogonal matrix $Q$
/// and an upper triangular matrix $R$, commonly used for least-squares regression.
#[derive(Debug, Clone, PartialEq)]
pub struct QRDecomposition {
    /// Orthogonal matrix ($Q$) of dimensions $M \times N$.
    pub q: Matrix,
    /// Upper triangular matrix ($R$) of dimensions $N \times N$.
    pub r: Matrix,
}

impl QRDecomposition {
    /// Decomposes matrix $A$ into $Q R$ using true Modified Gram–Schmidt orthogonalization (`REF-BUG-MATH-009`).
    pub fn new(matrix: &Matrix) -> Result<Self, LinearAlgebraError> {
        let m = matrix.rows;
        let n = matrix.columns;
        if m < n {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: "rows >= columns".to_string(),
                actual: format!("{m} < {n}"),
            });
        }

        let mut q_data = vec![0.0; m * n];
        let mut r_data = vec![0.0; n * n];

        let cols: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..m).map(|i| matrix[(i, j)]).collect())
            .collect();

        for j in 0..n {
            let mut v = cols[j].clone();

            for i in 0..j {
                // REF-BUG-MATH-009: Modified Gram-Schmidt projects the progressively updated `v`
                // onto `q_i`, preventing O(kappa(A) * eps) orthogonality loss.
                let mut dot = 0.0;
                for k in 0..m {
                    dot += q_data[k * n + i] * v[k];
                }
                r_data[i * n + j] = dot;

                for k in 0..m {
                    v[k] -= dot * q_data[k * n + i];
                }
            }

            let sum_sq: f64 = v.iter().map(|x| x * x).sum();
            let norm = sum_sq.sqrt();
            if norm <= 1e-15 {
                return Err(LinearAlgebraError::SingularMatrix);
            }

            r_data[j * n + j] = norm;
            for k in 0..m {
                q_data[k * n + j] = v[k] / norm;
            }
        }

        Ok(Self {
            q: Matrix::new(m, n, q_data),
            r: Matrix::new(n, n, r_data),
        })
    }

    /// Solves the least-squares problem $\min \|A x - b\|^2$.
    pub fn solve_least_squares(&self, b: &Vector) -> Result<Vector, LinearAlgebraError> {
        let m = self.q.rows;
        let n = self.q.columns;
        if b.count() != m {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: m.to_string(),
                actual: b.count().to_string(),
            });
        }

        // y = Q^T b
        let mut y = vec![0.0; n];
        for j in 0..n {
            let mut sum = 0.0;
            for i in 0..m {
                sum += self.q[(i, j)] * b[i];
            }
            y[j] = sum;
        }

        // Back-substitution: R x = y
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = 0.0;
            for j in (i + 1)..n {
                sum += self.r[(i, j)] * x[j];
            }
            let diag = self.r[(i, i)];
            if diag.abs() <= 1e-15 {
                return Err(LinearAlgebraError::SingularMatrix);
            }
            x[i] = (y[i] - sum) / diag;
        }

        Ok(Vector::new(x))
    }
}
