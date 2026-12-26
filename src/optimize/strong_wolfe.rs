// Copyright (c) 2026 the Sarita project authors
//
// strong_wolfe.rs
// sarita_math::optimize
//
// Strong Wolfe line search (Nocedal & Wright, Numerical Optimization, 2nd ed.,
// Algorithms 3.5 and 3.6) with safeguarded cubic interpolation in the zoom phase.

use crate::linalg::Vector;

use super::OptimizationError;

/// An accepted line-search step together with the data the caller needs for the next iteration.
#[derive(Debug, Clone, PartialEq)]
pub struct WolfeStep {
    /// Accepted step length $\alpha$.
    pub step: f64,
    /// New iterate $x + \alpha d$.
    pub x: Vector,
    /// Objective value at the new iterate.
    pub value: f64,
    /// Gradient at the new iterate.
    pub gradient: Vector,
    /// Number of combined value-and-gradient evaluations performed.
    pub evaluations: usize,
}

/// Strong Wolfe line search.
///
/// Finds $\alpha > 0$ with sufficient decrease $\phi(\alpha) \le \phi(0) + c_1 \alpha \phi'(0)$ and
/// the strong curvature condition $|\phi'(\alpha)| \le c_2 |\phi'(0)|$, where $\phi(\alpha) = f(x + \alpha d)$.
/// The curvature condition guarantees $s^\top y > 0$, which keeps quasi-Newton updates positive definite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrongWolfeLineSearch {
    /// Sufficient-decrease constant $c_1 \in (0, c_2)$, typically $10^{-4}$.
    pub c1: f64,
    /// Curvature constant $c_2 \in (c_1, 1)$, typically $0.9$ for quasi-Newton methods.
    pub c2: f64,
    /// Maximum number of value-and-gradient evaluations per search.
    pub max_evaluations: usize,
    /// Upper bound on the step length during bracketing.
    pub max_step: f64,
}

impl Default for StrongWolfeLineSearch {
    fn default() -> Self {
        Self::new(1e-4, 0.9, 40, 1e10)
    }
}

#[derive(Clone)]
struct Point {
    alpha: f64,
    value: f64,
    slope: f64,
    x: Vector,
    gradient: Vector,
}

impl StrongWolfeLineSearch {
    /// Creates a line search with the given constants.
    #[must_use]
    pub const fn new(c1: f64, c2: f64, max_evaluations: usize, max_step: f64) -> Self {
        Self {
            c1,
            c2,
            max_evaluations,
            max_step,
        }
    }

    /// Searches along `direction` from `x`, given the value `value0` and gradient `gradient0` at `x`.
    /// `value_and_gradient` returns $(f(z), \nabla f(z))$.
    ///
    /// # Errors
    /// Returns [`OptimizationError::LineSearchFailed`] if `direction` is not a descent direction, or
    /// no point with sufficient decrease is found within `max_evaluations`.
    pub fn search<F>(
        &self,
        value_and_gradient: &mut F,
        x: &Vector,
        direction: &Vector,
        value0: f64,
        gradient0: &Vector,
        initial_step: f64,
    ) -> Result<WolfeStep, OptimizationError>
    where
        F: FnMut(&Vector) -> (f64, Vector),
    {
        let slope0 = gradient0.dot(direction);
        if slope0.is_nan() || slope0 >= 0.0 {
            return Err(OptimizationError::LineSearchFailed {
                reason: "search direction is not a descent direction".to_string(),
            });
        }
        let mut evals = 0usize;
        let mut eval = |alpha: f64, evals: &mut usize| {
            *evals += 1;
            let xa = x + &(direction * alpha);
            let (value, gradient) = value_and_gradient(&xa);
            let slope = gradient.dot(direction);
            Point {
                alpha,
                value,
                slope,
                x: xa,
                gradient,
            }
        };
        let armijo = |p: &Point| p.value <= value0 + self.c1 * p.alpha * slope0;
        let curvature = |p: &Point| p.slope.abs() <= -self.c2 * slope0;

        let mut prev = Point {
            alpha: 0.0,
            value: value0,
            slope: slope0,
            x: x.clone(),
            gradient: gradient0.clone(),
        };
        let mut alpha = initial_step.clamp(f64::MIN_POSITIVE, self.max_step);
        let (mut lo, mut hi);
        loop {
            if evals >= self.max_evaluations {
                return Self::fallback(&prev, evals);
            }
            let cur = eval(alpha, &mut evals);
            if !cur.value.is_finite() || !armijo(&cur) || (evals > 1 && cur.value >= prev.value) {
                (lo, hi) = (prev, cur);
                break;
            }
            if curvature(&cur) {
                return Ok(Self::accept(cur, evals));
            }
            if cur.slope >= 0.0 {
                (lo, hi) = (cur, prev);
                break;
            }
            alpha = (2.0 * cur.alpha).min(self.max_step);
            if cur.alpha >= self.max_step {
                return Ok(Self::accept(cur, evals));
            }
            prev = cur;
        }

        // Zoom (Algorithm 3.6): `lo` satisfies sufficient decrease with the lowest value so far.
        while evals < self.max_evaluations {
            let a = Self::cubic_step(&lo, &hi);
            let cur = eval(a, &mut evals);
            if !cur.value.is_finite() || !armijo(&cur) || cur.value >= lo.value {
                hi = cur;
            } else {
                if curvature(&cur) {
                    return Ok(Self::accept(cur, evals));
                }
                if cur.slope * (hi.alpha - lo.alpha) >= 0.0 {
                    hi = lo;
                }
                lo = cur;
            }
            if (hi.alpha - lo.alpha).abs() <= f64::EPSILON * lo.alpha.abs().max(1.0) {
                break;
            }
        }
        Self::fallback(&lo, evals)
    }

    /// Minimizer of the cubic interpolating (value, slope) at both ends, safeguarded to the
    /// middle 80% of the interval; bisection if the cubic is degenerate.
    fn cubic_step(lo: &Point, hi: &Point) -> f64 {
        let (a, b) = (lo.alpha, hi.alpha);
        let d1 = lo.slope + hi.slope - 3.0 * (lo.value - hi.value) / (a - b);
        let disc = d1 * d1 - lo.slope * hi.slope;
        let mid = f64::midpoint(a, b);
        if disc.is_nan() || disc < 0.0 {
            return mid;
        }
        let d2 = (b - a).signum() * disc.sqrt();
        let candidate = b - (b - a) * (hi.slope + d2 - d1) / (hi.slope - lo.slope + 2.0 * d2);
        let (left, right) = (a.min(b), a.max(b));
        let margin = 0.1 * (right - left);
        if candidate.is_finite() && candidate > left + margin && candidate < right - margin {
            candidate
        } else {
            mid
        }
    }

    /// Accepts the best sufficient-decrease point found if the curvature test could not be met.
    fn fallback(best: &Point, evals: usize) -> Result<WolfeStep, OptimizationError> {
        if best.alpha > 0.0 {
            Ok(Self::accept(best.clone(), evals))
        } else {
            Err(OptimizationError::LineSearchFailed {
                reason: "no step satisfying sufficient decrease was found".to_string(),
            })
        }
    }

    fn accept(p: Point, evaluations: usize) -> WolfeStep {
        WolfeStep {
            step: p.alpha,
            x: p.x,
            value: p.value,
            gradient: p.gradient,
            evaluations,
        }
    }
}
