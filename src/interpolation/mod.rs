// Copyright (c) 2026 the Sarita project authors
//
// mod.rs
// sarita_math::interpolation
//
// Monotonic Piecewise Cubic Hermite Interpolating Polynomial (PCHIP)
// and non-oscillatory Akima cubic spline interpolation (`REF-BUG-MATH-005`).

/// Non-oscillatory Akima cubic spline (`REF-BUG-MATH-005`).
pub mod akima;
/// Monotonic Piecewise Cubic Hermite Interpolating Polynomial (PCHIP).
pub mod cubic_hermite;

use thiserror::Error;

pub use akima::AkimaSpline;
pub use cubic_hermite::CubicHermiteSpline;

/// Errors returned by spline and interpolation routines.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum InterpolationError {
    /// Insufficient number of data points for spline construction.
    #[error("insufficient points for interpolation: required {required}, actual {actual}")]
    InsufficientPoints {
        /// Minimum number of coordinates required.
        required: usize,
        /// Actual number of coordinates provided.
        actual: usize,
    },

    /// X coordinates are not strictly monotonically increasing.
    #[error("interpolation x-coordinates must be strictly monotonically increasing")]
    NonMonotonicCoordinates,

    /// Queried point lies outside the interpolation domain.
    #[error("query coordinate {x} is out of interpolation bounds {range}")]
    OutOfBounds {
        /// Queried abscissa.
        x: f64,
        /// Formatted valid domain `[x_min, x_max]`.
        range: String,
    },
}
