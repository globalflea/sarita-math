// Copyright (c) 2026 the Sarita project authors
//
// cubic_hermite.rs
// sarita_math::interpolation
//
// Monotonic Piecewise Cubic Hermite Interpolating Polynomial (PCHIP)
// using Fritsch-Carlson / Brodlie weighted harmonic mean tangents.

use serde::{Deserialize, Serialize};

use super::InterpolationError;

/// Monotonic Piecewise Cubic Hermite Interpolating Polynomial (PCHIP).
///
/// Preserves monotonicity and prevents overshoot between data points,
/// essential for financial yield curve construction and cumulative distribution interpolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CubicHermiteSpline {
    /// Strictly increasing abscissae ($x_0 < x_1 < \dots < x_{n-1}$).
    pub x: Vec<f64>,
    /// Ordinate values ($y_0, \dots, y_{n-1}$).
    pub y: Vec<f64>,
    d: Vec<f64>,
}

impl CubicHermiteSpline {
    /// Constructs a monotonic cubic Hermite spline from coordinate slices `x` and `y`.
    ///
    /// # Errors
    /// Returns [`InterpolationError`] if `x.len() < 2`, `x.len() != y.len()`, or `x` is not strictly increasing.
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self, InterpolationError> {
        let n = x.len();
        if n < 2 {
            return Err(InterpolationError::InsufficientPoints {
                required: 2,
                actual: n,
            });
        }
        if y.len() != n {
            return Err(InterpolationError::InsufficientPoints {
                required: n,
                actual: y.len(),
            });
        }
        for i in 0..(n - 1) {
            if x[i + 1] <= x[i] || x[i + 1].is_nan() || x[i].is_nan() {
                return Err(InterpolationError::NonMonotonicCoordinates);
            }
        }

        let mut deltas = vec![0.0; n - 1];
        let mut h = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            h[i] = x[i + 1] - x[i];
            deltas[i] = (y[i + 1] - y[i]) / h[i];
        }

        let mut tangents = vec![0.0; n];
        for i in 1..(n - 1) {
            let d1 = deltas[i - 1];
            let d2 = deltas[i];
            if d1 * d2 > 0.0 {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                tangents[i] = (w1 + w2) / (w1 / d1 + w2 / d2);
            } else {
                tangents[i] = 0.0;
            }
        }
        tangents[0] = deltas[0];
        tangents[n - 1] = deltas[n - 2];

        Ok(Self { x, y, d: tangents })
    }

    /// Evaluates the spline at position `query_x`.
    ///
    /// # Errors
    /// Returns [`InterpolationError::OutOfBounds`] if `query_x` lies outside `[x[0], x[n - 1]]`.
    pub fn evaluate(&self, query_x: f64) -> Result<f64, InterpolationError> {
        let n = self.x.len();
        if !(query_x >= self.x[0] && query_x <= self.x[n - 1]) {
            return Err(InterpolationError::OutOfBounds {
                x: query_x,
                range: format!("[{}, {}]", self.x[0], self.x[n - 1]),
            });
        }

        let mut low = 0usize;
        let mut high = n - 2;
        while low < high {
            let mid = (low + high).div_ceil(2);
            if self.x[mid] <= query_x {
                low = mid;
            } else {
                high = mid - 1;
            }
        }

        let i = low;
        let h = self.x[i + 1] - self.x[i];
        let t = (query_x - self.x[i]) / h;
        let t2 = t * t;
        let t3 = t2 * t;

        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;

        Ok(h00 * self.y[i] + h10 * h * self.d[i] + h01 * self.y[i + 1] + h11 * h * self.d[i + 1])
    }
}
