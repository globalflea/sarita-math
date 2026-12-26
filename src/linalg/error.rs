// Copyright (c) 2026 the Sarita project authors

use thiserror::Error;

/// Strongly typed domain errors emitted by linear algebra routines.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LinearAlgebraError {
    /// Vector or matrix dimensions do not conform to operational contracts.
    #[error("dimension mismatch: expected {expected}, actual {actual}")]
    DimensionMismatch {
        /// Expected dimension specification.
        expected: String,
        /// Actual dimension encountered.
        actual: String,
    },

    /// Matrix inversion or decomposition failed because the matrix is singular or near-singular.
    #[error("matrix is singular or near-singular")]
    SingularMatrix,

    /// Matrix must be square for the requested operation.
    #[error("matrix must be square, got {rows}x{columns}")]
    NonSquareMatrix {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        columns: usize,
    },

    /// Matrix must be symmetric positive-definite for Cholesky decomposition.
    #[error("matrix is not symmetric positive-definite")]
    NotPositiveDefinite,

    /// Requested index is outside the valid boundary.
    #[error("index {index} out of bounds {bounds}")]
    IndexOutOfBounds {
        /// Requested index.
        index: usize,
        /// Valid bounds description.
        bounds: String,
    },

    /// Solver failed to converge within the specified tolerance or iterations.
    #[error("convergence failed: {reason}")]
    ConvergenceFailed {
        /// Reason for failure.
        reason: String,
    },
}

/// Alias for [`LinearAlgebraError`] used across linear algebra and signal processing routines.
pub type MathError = LinearAlgebraError;
