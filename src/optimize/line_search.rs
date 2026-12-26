// Copyright (c) 2026 the Sarita project authors
//
// line_search.rs
// sarita_math::optimize
//
// Backtracking line search algorithm satisfying the Armijo sufficient-decrease
// condition with exact function evaluation counting (`REF-BUG-MATH-012`).

use crate::linalg::Vector;

use super::OptimizationError;

/// Backtracking line search algorithm satisfying the Armijo condition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineSearch {
    /// Armijo sufficient decrease coefficient ($c_1 \in (0, 1)$).
    pub c1: f64,
    /// Step shrinkage reduction factor ($\rho \in (0, 1)$).
    pub rho: f64,
}

impl Default for LineSearch {
    fn default() -> Self {
        Self::new(1e-4, 0.5)
    }
}

impl LineSearch {
    /// Creates a new `LineSearch` with Armijo constant `c1` and shrinkage factor `rho`.
    #[must_use]
    pub const fn new(c1: f64, rho: f64) -> Self {
        Self { c1, rho }
    }

    /// Performs backtracking line search along search direction `direction`, returning
    /// `(step_size, new_x, new_f, evaluations)` (`REF-BUG-MATH-012`).
    ///
    /// # Errors
    /// Returns [`OptimizationError::LineSearchFailed`] if `direction` is not a descent direction
    /// or the Armijo condition is not satisfied within `max_steps`.
    #[allow(clippy::too_many_arguments)]
    pub fn search<F>(
        &self,
        f: &F,
        x: &Vector,
        direction: &Vector,
        current_f: f64,
        gradient: &Vector,
        initial_step: f64,
        max_steps: usize,
    ) -> Result<(f64, Vector, f64, usize), OptimizationError>
    where
        F: Fn(&Vector) -> f64,
    {
        let mut alpha = initial_step;
        let directional_derivative = gradient.dot(direction);

        if directional_derivative >= 0.0 || directional_derivative.is_nan() {
            return Err(OptimizationError::LineSearchFailed {
                reason: "Search direction is not a descent direction".to_string(),
            });
        }

        for step in 0..max_steps {
            let candidate_x = x + &(direction * alpha);
            let candidate_f = f(&candidate_x);

            if candidate_f <= current_f + self.c1 * alpha * directional_derivative {
                return Ok((alpha, candidate_x, candidate_f, step + 1));
            }

            alpha *= self.rho;
        }

        Err(OptimizationError::LineSearchFailed {
            reason: "Armijo condition not satisfied within maximum steps".to_string(),
        })
    }
}
