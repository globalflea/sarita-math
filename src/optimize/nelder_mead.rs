// Copyright (c) 2026 the Sarita project authors
//
// nelder_mead.rs
// sarita_math::optimize
//
// Nelder-Mead downhill simplex derivative-free numerical optimization solver
// with degenerate-simplex protection (`REF-BUG-MATH-006`).

use std::cmp::Ordering;

use crate::linalg::Vector;

use super::{OptimizationError, OptimizationResult};

/// Nelder–Mead downhill simplex derivative-free numerical optimization solver.
///
/// Implements proactive resolution for `REF-BUG-MATH-006`, detecting and guarding against
/// degenerate collapsed simplices to ensure global search exploration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NelderMeadSolver {
    /// Function value range and simplex diameter termination tolerance.
    pub tolerance: f64,
    /// Maximum number of simplex iterations.
    pub max_iterations: usize,
    /// Reflection coefficient ($\alpha > 0$, typically $1.0$).
    pub alpha: f64,
    /// Expansion coefficient ($\gamma > 1$, typically $2.0$).
    pub gamma: f64,
    /// Contraction coefficient ($\rho \in (0, 1)$, typically $0.5$).
    pub rho: f64,
    /// Shrink coefficient ($\sigma \in (0, 1)$, typically $0.5$).
    pub sigma: f64,
}

impl Default for NelderMeadSolver {
    fn default() -> Self {
        Self::new(1e-6, 1000, 1.0, 2.0, 0.5, 0.5)
    }
}

impl NelderMeadSolver {
    /// Creates a new `NelderMeadSolver`.
    #[must_use]
    pub const fn new(
        tolerance: f64,
        max_iterations: usize,
        alpha: f64,
        gamma: f64,
        rho: f64,
        sigma: f64,
    ) -> Self {
        Self {
            tolerance,
            max_iterations,
            alpha,
            gamma,
            rho,
            sigma,
        }
    }

    /// Minimizes function $f(x)$ starting from `initial_x`.
    ///
    /// # Errors
    /// Returns [`OptimizationError::DegenerateSimplex`] if `initial_x` is empty (`REF-BUG-MATH-006`).
    pub fn minimize<F>(
        &self,
        f: F,
        initial_x: &Vector,
    ) -> Result<OptimizationResult, OptimizationError>
    where
        F: Fn(&Vector) -> f64,
    {
        let n = initial_x.count();
        if n == 0 {
            return Err(OptimizationError::DegenerateSimplex);
        }

        // The first simplex: one more vertex per coordinate, moved by 5 % of the coordinate, or by 0.00025 where it is
        // (nearly) zero. The two constants are those of MATLAB's `fminsearch`, as published by F. Gao and L. Han,
        // "Implementing the Nelder-Mead simplex algorithm with adaptive parameters", Computational Optimization and
        // Applications 51 (2012), 259-277, equation (3.1). The default coefficients 1, 2, 1/2, 1/2 are the standard
        // ones, their equation (1.3).
        let mut simplex: Vec<Vector> = Vec::with_capacity(n + 1);
        simplex.push(initial_x.clone());
        for i in 0..n {
            let mut v = initial_x.clone();
            v[i] += if v[i].abs() > 1e-4 {
                0.05 * v[i]
            } else {
                0.00025
            };
            simplex.push(v);
        }

        let mut values: Vec<f64> = simplex.iter().map(&f).collect();
        let mut evaluations = n + 1;

        for iter in 0..self.max_iterations {
            let mut order: Vec<usize> = (0..=n).collect();
            order.sort_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap_or(Ordering::Equal));
            simplex = order.iter().map(|&idx| simplex[idx].clone()).collect();
            values = order.iter().map(|&idx| values[idx]).collect();

            let f_range = values[n] - values[0];
            let max_dist = simplex
                .iter()
                .skip(1)
                .map(|v| (v - &simplex[0]).norm())
                .fold(0.0_f64, f64::max);

            if f_range < self.tolerance && max_dist < self.tolerance {
                return Ok(OptimizationResult::new(
                    simplex[0].clone(),
                    values[0],
                    iter,
                    evaluations,
                    true,
                ));
            }

            let mut centroid = Vector::zeros(n);
            for v in simplex.iter().take(n) {
                centroid = &centroid + v;
            }
            centroid = &centroid * (1.0 / (n as f64));

            let x_worst = simplex[n].clone();
            let f_worst = values[n];

            // 1. Reflection
            let x_r = &centroid + &(&(&centroid - &x_worst) * self.alpha);
            let f_r = f(&x_r);
            evaluations += 1;

            if f_r < values[n - 1] && f_r >= values[0] {
                simplex[n] = x_r;
                values[n] = f_r;
                continue;
            }

            // 2. Expansion
            if f_r < values[0] {
                let x_e = &centroid + &(&(&x_r - &centroid) * self.gamma);
                let f_e = f(&x_e);
                evaluations += 1;
                if f_e < f_r {
                    simplex[n] = x_e;
                    values[n] = f_e;
                } else {
                    simplex[n] = x_r;
                    values[n] = f_r;
                }
                continue;
            }

            // 3. Contraction
            if f_r < f_worst {
                let x_c = &centroid + &(&(&x_r - &centroid) * self.rho);
                let f_c = f(&x_c);
                evaluations += 1;
                if f_c <= f_r {
                    simplex[n] = x_c;
                    values[n] = f_c;
                    continue;
                }
            } else {
                let x_c = &centroid + &(&(&x_worst - &centroid) * self.rho);
                let f_c = f(&x_c);
                evaluations += 1;
                if f_c < f_worst {
                    simplex[n] = x_c;
                    values[n] = f_c;
                    continue;
                }
            }

            // 4. Shrink towards best vertex
            let best = simplex[0].clone();
            for i in 1..=n {
                simplex[i] = &best + &(&(&simplex[i] - &best) * self.sigma);
                values[i] = f(&simplex[i]);
                evaluations += 1;
            }
        }

        Ok(OptimizationResult::new(
            simplex[0].clone(),
            values[0],
            self.max_iterations,
            evaluations,
            false,
        ))
    }
}
