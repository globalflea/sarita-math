// Copyright (c) 2026 the Sarita project authors
//
// mod.rs
// sarita_math::calculus
//
// Automatic differentiation via dual numbers, central finite-difference
// gradients/Hessians/Jacobians, and adaptive 7/15-point Gauss-Kronrod quadrature.

/// Forward-mode automatic differentiation dual numbers ($a + b\epsilon$).
pub mod dual_number;
/// Central finite-difference derivatives, gradients, Hessians, and Jacobians.
pub mod finite_difference;
/// Adaptive 7/15-point Gauss–Kronrod numerical quadrature.
pub mod quadrature;

use thiserror::Error;

pub use dual_number::DualNumber;
pub use finite_difference::FiniteDifference;
pub use quadrature::GaussKronrodQuadrature;

/// Errors returned by numerical calculus and quadrature routines.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CalculusError {
    /// Adaptive quadrature exceeded maximum recursion depth (`REF-BUG-MATH-007`).
    #[error("adaptive quadrature exceeded maximum recursion depth ({depth})")]
    MaxRecursionDepthExceeded {
        /// Maximum recursion depth reached.
        depth: usize,
    },

    /// Function singularity or non-integrable asymptote encountered (`REF-BUG-MATH-007`).
    #[error("singularity or interval collapse detected on {interval}")]
    SingularityDetected {
        /// Interval description where subinterval collapsed.
        interval: String,
    },

    /// Step size collapsed below machine precision or endpoints were `NaN`.
    #[error("step size underflow or NaN integration bounds")]
    StepSizeUnderflow,
}
