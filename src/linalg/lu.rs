// Copyright (c) 2026 the Sarita project authors

use super::error::LinearAlgebraError;
use super::matrix::Matrix;
use super::vector::Vector;

/// LU decomposition with partial pivoting ($P A = L U$).
///
/// Used for computing matrix determinants, solving linear systems ($A x = b$),
/// and calculating matrix inverses ($A^{-1}$).
#[derive(Debug, Clone, PartialEq)]
pub struct LUDecomposition {
    /// Combined LU factors stored in row-major matrix form.
    pub lu: Matrix,
    /// Pivot permutations vector ($P$).
    pub pivots: Vec<usize>,
    /// Parity of row exchanges (+1.0 or -1.0).
    pub pivot_sign: f64,
}

impl LUDecomposition {
    /// Factorizes a square matrix $A$ into $P A = L U$.
    pub fn new(matrix: &Matrix) -> Result<Self, LinearAlgebraError> {
        if !matrix.is_square() {
            return Err(LinearAlgebraError::NonSquareMatrix {
                rows: matrix.rows,
                columns: matrix.columns,
            });
        }
        let n = matrix.rows;
        let mut a = matrix.storage.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        let mut sign = 1.0;

        for j in 0..n {
            // Find pivot in column j
            let mut max_val = 0.0;
            let mut p = j;
            for i in j..n {
                let val = a[i * n + j].abs();
                if val > max_val {
                    max_val = val;
                    p = i;
                }
            }

            if max_val <= 1e-15 {
                return Err(LinearAlgebraError::SingularMatrix);
            }

            // Swap rows if necessary
            if p != j {
                for k in 0..n {
                    a.swap(p * n + k, j * n + k);
                }
                piv.swap(p, j);
                sign = -sign;
            }

            // Compute multipliers and eliminate
            let diag = a[j * n + j];
            for i in (j + 1)..n {
                let factor = a[i * n + j] / diag;
                a[i * n + j] = factor;
                for k in (j + 1)..n {
                    a[i * n + k] -= factor * a[j * n + k];
                }
            }
        }

        Ok(Self {
            lu: Matrix::new(n, n, a),
            pivots: piv,
            pivot_sign: sign,
        })
    }

    /// Computes the determinant of the original matrix ($\det(A)$).
    pub fn determinant(&self) -> f64 {
        let n = self.lu.rows;
        let mut det = self.pivot_sign;
        for i in 0..n {
            det *= self.lu[(i, i)];
        }
        det
    }

    /// Solves the linear system $A x = b$.
    pub fn solve(&self, b: &Vector) -> Result<Vector, LinearAlgebraError> {
        let n = self.lu.rows;
        if b.count() != n {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: n.to_string(),
                actual: b.count().to_string(),
            });
        }

        // Apply pivot permutation to rhs
        let mut x = vec![0.0; n];
        for i in 0..n {
            x[i] = b[self.pivots[i]];
        }

        // Forward substitution: L y = P b
        for i in 0..n {
            for k in 0..i {
                x[i] -= self.lu[(i, k)] * x[k];
            }
        }

        // Backward substitution: U x = y
        for i in (0..n).rev() {
            for k in (i + 1)..n {
                x[i] -= self.lu[(i, k)] * x[k];
            }
            x[i] /= self.lu[(i, i)];
        }

        Ok(Vector::new(x))
    }

    /// Computes the inverse matrix ($A^{-1}$).
    pub fn inverse(&self) -> Result<Matrix, LinearAlgebraError> {
        let n = self.lu.rows;
        let mut inv_data = vec![0.0; n * n];

        for col in 0..n {
            let mut e = Vector::zeros(n);
            e[col] = 1.0;
            let x = self.solve(&e)?;
            for row in 0..n {
                inv_data[row * n + col] = x[row];
            }
        }

        Ok(Matrix::new(n, n, inv_data))
    }
}
