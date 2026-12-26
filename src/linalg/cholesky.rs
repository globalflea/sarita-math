// Copyright (c) 2026 the Sarita project authors

use super::error::LinearAlgebraError;
use super::matrix::Matrix;
use super::vector::Vector;

/// Cholesky decomposition of a symmetric positive-definite matrix ($A = L L^T$).
#[derive(Debug, Clone, PartialEq)]
pub struct CholeskyDecomposition {
    /// Lower triangular matrix factor ($L$).
    pub lower_triangular: Matrix,
}

impl CholeskyDecomposition {
    /// Decomposes a symmetric positive-definite matrix into $A = L L^T$.
    ///
    /// Includes proactive symmetry validation (`REF-BUG-MATH-010`) so asymmetric matrices
    /// are rejected rather than silently decomposed from their lower triangle.
    pub fn new(matrix: &Matrix) -> Result<Self, LinearAlgebraError> {
        if !matrix.is_square() {
            return Err(LinearAlgebraError::NonSquareMatrix {
                rows: matrix.rows,
                columns: matrix.columns,
            });
        }
        let n = matrix.rows;

        // REF-BUG-MATH-010: Verify symmetry A_{ij} == A_{ji} before decomposition
        for i in 0..n {
            for j in (i + 1)..n {
                let a_ij = matrix[(i, j)];
                let a_ji = matrix[(j, i)];
                let scale = a_ij.abs().max(a_ji.abs()).max(1.0);
                if (a_ij - a_ji).abs() > 1e-12 * scale {
                    return Err(LinearAlgebraError::NotPositiveDefinite);
                }
            }
        }

        let mut l_data = vec![0.0; n * n];

        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                for k in 0..j {
                    sum += l_data[i * n + k] * l_data[j * n + k];
                }

                if i == j {
                    let d = matrix[(i, i)] - sum;
                    if d <= 1e-15 {
                        return Err(LinearAlgebraError::NotPositiveDefinite);
                    }
                    l_data[i * n + j] = d.sqrt();
                } else {
                    let l_jj = l_data[j * n + j];
                    if l_jj.abs() <= 1e-15 {
                        return Err(LinearAlgebraError::SingularMatrix);
                    }
                    l_data[i * n + j] = (matrix[(i, j)] - sum) / l_jj;
                }
            }
        }

        Ok(Self {
            lower_triangular: Matrix::new(n, n, l_data),
        })
    }

    /// Computes the determinant of the original matrix ($\det(A) = \prod L_{ii}^2$).
    pub fn determinant(&self) -> f64 {
        let n = self.lower_triangular.rows;
        let mut prod = 1.0;
        for i in 0..n {
            let diag = self.lower_triangular[(i, i)];
            prod *= diag * diag;
        }
        prod
    }

    /// Solves the linear system $A x = b$ using forward and back substitution.
    pub fn solve(&self, b: &Vector) -> Result<Vector, LinearAlgebraError> {
        let n = self.lower_triangular.rows;
        if b.count() != n {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: n.to_string(),
                actual: b.count().to_string(),
            });
        }

        // Forward solve: L y = b
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = 0.0;
            for k in 0..i {
                sum += self.lower_triangular[(i, k)] * y[k];
            }
            y[i] = (b[i] - sum) / self.lower_triangular[(i, i)];
        }

        // Backward solve: L^T x = y
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = 0.0;
            for k in (i + 1)..n {
                sum += self.lower_triangular[(k, i)] * x[k];
            }
            x[i] = (y[i] - sum) / self.lower_triangular[(i, i)];
        }

        Ok(Vector::new(x))
    }
}
