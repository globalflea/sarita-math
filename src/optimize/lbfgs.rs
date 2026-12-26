// Copyright (c) 2026 the Sarita project authors
//
// lbfgs.rs
// sarita_math::optimize
//
// Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) continuous optimization
// solver with a strong Wolfe line search (`REF-BUG-MATH-003`) and exact objective
// evaluation accounting (`REF-BUG-MATH-012`).

use std::cell::Cell;
use std::collections::VecDeque;

use crate::calculus::FiniteDifference;
use crate::linalg::Vector;

use super::{OptimizationError, OptimizationResult, StrongWolfeLineSearch};

/// Limited-memory Broyden–Fletcher–Goldfarb–Shanno (L-BFGS) continuous optimization solver.
///
/// - `REF-BUG-MATH-003`: steps satisfy the strong Wolfe conditions, which guarantee
///   $s_k^\top y_k > 0$ on any smooth objective, so every stored pair keeps the inverse-Hessian
///   approximation positive definite without damping. Pairs with negligible curvature
///   ($s^\top y \le 10^{-10}\|s\|\|y\|$) are skipped. History is a bounded `VecDeque`.
/// - `REF-BUG-MATH-012`: `function_evaluations` counts every call of the objective made by the
///   solver, including the calls made by finite-difference gradients in [`minimize`](Self::minimize).
///
/// If a line search cannot make progress (e.g. at a kink or under gradient noise), the history is
/// reset and steepest descent is retried once; if that also fails the best iterate so far is
/// returned with `is_converged == false`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LBFGSSolver {
    /// Number of past corrections stored in memory ($m$, typically 5–20).
    pub history_size: usize,
    /// Gradient norm termination tolerance.
    pub gradient_tolerance: f64,
    /// Maximum solver iterations allowed.
    pub max_iterations: usize,
    /// Strong Wolfe line search parameters.
    pub line_search: StrongWolfeLineSearch,
}

impl Default for LBFGSSolver {
    fn default() -> Self {
        Self::new(10, 1e-5, 500, StrongWolfeLineSearch::default())
    }
}

impl LBFGSSolver {
    /// Creates a new `LBFGSSolver`.
    #[must_use]
    pub const fn new(
        history_size: usize,
        gradient_tolerance: f64,
        max_iterations: usize,
        line_search: StrongWolfeLineSearch,
    ) -> Self {
        Self {
            history_size,
            gradient_tolerance,
            max_iterations,
            line_search,
        }
    }

    /// Minimizes scalar function `f` using central finite-difference gradients.
    ///
    /// # Errors
    /// Currently infallible; the `Result` is kept for API stability.
    pub fn minimize<F>(
        &self,
        f: F,
        initial_x: &Vector,
    ) -> Result<OptimizationResult, OptimizationError>
    where
        F: Fn(&Vector) -> f64,
    {
        let calls = Cell::new(0usize);
        let counted = |x: &Vector| {
            calls.set(calls.get() + 1);
            f(x)
        };
        let result = self.run(
            &counted,
            &|x| FiniteDifference::gradient(counted, x),
            initial_x,
        );
        Ok(OptimizationResult {
            function_evaluations: calls.get(),
            ..result
        })
    }

    /// Minimizes scalar function `f` with an explicit gradient closure `grad_fn`.
    ///
    /// # Errors
    /// Currently infallible; the `Result` is kept for API stability.
    pub fn minimize_with_gradient<F, G>(
        &self,
        f: F,
        grad_fn: G,
        initial_x: &Vector,
    ) -> Result<OptimizationResult, OptimizationError>
    where
        F: Fn(&Vector) -> f64,
        G: Fn(&Vector) -> Vector,
    {
        let calls = Cell::new(0usize);
        let counted = |x: &Vector| {
            calls.set(calls.get() + 1);
            f(x)
        };
        let result = self.run(&counted, &grad_fn, initial_x);
        Ok(OptimizationResult {
            function_evaluations: calls.get(),
            ..result
        })
    }

    fn run(
        &self,
        f: &dyn Fn(&Vector) -> f64,
        grad_fn: &dyn Fn(&Vector) -> Vector,
        initial_x: &Vector,
    ) -> OptimizationResult {
        let mut value_and_gradient = |z: &Vector| (f(z), grad_fn(z));
        let mut x = initial_x.clone();
        let (mut value, mut g) = value_and_gradient(&x);

        let cap = self.history_size.max(1);
        let mut history: VecDeque<(Vector, Vector, f64)> = VecDeque::with_capacity(cap);

        for iter in 0..self.max_iterations {
            let g_norm = g.norm();
            if g_norm < self.gradient_tolerance {
                return OptimizationResult::new(x, value, iter, 0, true);
            }

            let mut direction = Self::two_loop_direction(&g, &history);
            let mut initial_step = 1.0;
            let slope = g.dot(&direction);
            if history.is_empty() || slope.is_nan() || slope >= 0.0 {
                history.clear();
                direction = -&g;
                // Unit-length first step along steepest descent.
                initial_step = (1.0 / g_norm).min(1.0);
            }

            let step = match self.line_search.search(
                &mut value_and_gradient,
                &x,
                &direction,
                value,
                &g,
                initial_step,
            ) {
                Ok(step) => step,
                Err(_) if !history.is_empty() => {
                    // Stale curvature information: restart from steepest descent next iteration.
                    history.clear();
                    continue;
                }
                Err(_) => return OptimizationResult::new(x, value, iter, 0, false),
            };

            let s = &step.x - &x;
            let y = &step.gradient - &g;
            let sy = s.dot(&y);
            if sy > 1e-10 * s.norm() * y.norm() && self.history_size > 0 {
                if history.len() >= self.history_size {
                    history.pop_front();
                }
                history.push_back((s, y, 1.0 / sy));
            }
            x = step.x;
            value = step.value;
            g = step.gradient;
        }

        let converged = g.norm() < self.gradient_tolerance;
        OptimizationResult::new(x, value, self.max_iterations, 0, converged)
    }

    /// Two-loop recursion: returns $-H_k g$ for the L-BFGS inverse-Hessian approximation $H_k$.
    fn two_loop_direction(g: &Vector, history: &VecDeque<(Vector, Vector, f64)>) -> Vector {
        let mut q = g.clone();
        let mut alphas = vec![0.0; history.len()];
        for (i, (s, y, rho)) in history.iter().enumerate().rev() {
            let alpha = rho * s.dot(&q);
            alphas[i] = alpha;
            q = &q - &(y * alpha);
        }
        let mut r = match history.back() {
            Some((s, y, _)) => {
                let yy = y.dot(y);
                let gamma = if yy > 0.0 { s.dot(y) / yy } else { 1.0 };
                &q * gamma
            }
            None => q,
        };
        for (i, (s, y, rho)) in history.iter().enumerate() {
            let beta = rho * y.dot(&r);
            r = &r + &(s * (alphas[i] - beta));
        }
        -r
    }
}
