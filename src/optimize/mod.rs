// Copyright (c) 2026 the Sarita project authors
//
// mod.rs
// sarita_math::optimize
//
// Continuous multivariate optimization solvers: Limited-Memory BFGS (L-BFGS)
// with a strong Wolfe line search (`REF-BUG-MATH-003`), Nelder-Mead simplex
// (`REF-BUG-MATH-006`), and Armijo backtracking line search.

/// Limited-Memory BFGS (L-BFGS) quasi-Newton solver (`REF-BUG-MATH-003`).
pub mod lbfgs;
/// Armijo backtracking line search.
pub mod line_search;
/// Derivative-free Nelder–Mead downhill simplex solver (`REF-BUG-MATH-006`).
pub mod nelder_mead;
/// Strong Wolfe line search (Nocedal & Wright Algorithms 3.5/3.6).
pub mod strong_wolfe;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::linalg::Vector;

pub use lbfgs::LBFGSSolver;
pub use line_search::LineSearch;
pub use nelder_mead::NelderMeadSolver;
pub use strong_wolfe::{StrongWolfeLineSearch, WolfeStep};

/// Errors returned by numerical optimization solvers.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OptimizationError {
    /// Maximum number of solver iterations reached without convergence.
    #[error("maximum solver iterations ({iterations}) reached without convergence")]
    MaxIterationsReached {
        /// Iteration count reached.
        iterations: usize,
    },

    /// Line search failed to find an acceptable step size satisfying Armijo / Wolfe conditions.
    #[error("line search failed: {reason}")]
    LineSearchFailed {
        /// Diagnostic failure reason.
        reason: String,
    },

    /// Initial simplex was collapsed or degenerate (`REF-BUG-MATH-006`).
    #[error("initial simplex is empty or dimensionally degenerate")]
    DegenerateSimplex,

    /// Problem was unbounded or infeasible.
    #[error("optimization problem is infeasible or unbounded")]
    InfeasibleProblem,
}

/// Encapsulates the outcome of a numerical optimization run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationResult {
    /// Optimal or terminating parameter vector ($x^*$).
    pub solution: Vector,
    /// Objective function value at the terminating point ($f(x^*)$).
    pub minimum_value: f64,
    /// Total number of solver iterations executed.
    pub iterations: usize,
    /// Total number of objective evaluations performed.
    pub function_evaluations: usize,
    /// Indicates whether convergence criteria were satisfied.
    pub is_converged: bool,
}

impl OptimizationResult {
    /// Creates a new `OptimizationResult`.
    #[must_use]
    pub fn new(
        solution: Vector,
        minimum_value: f64,
        iterations: usize,
        function_evaluations: usize,
        is_converged: bool,
    ) -> Self {
        Self {
            solution,
            minimum_value,
            iterations,
            function_evaluations,
            is_converged,
        }
    }
}
