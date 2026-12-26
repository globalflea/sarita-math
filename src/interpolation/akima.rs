// Copyright (c) 2026 the Sarita project authors
//
// akima.rs
// sarita_math::interpolation
//
// Non-oscillatory cubic spline interpolation based on Hiroshi Akima's 1970
// algorithm with collinear zero-denominator protection (`REF-BUG-MATH-005`).

use serde::{Deserialize, Serialize};

use super::InterpolationError;

/// Non-oscillatory cubic spline interpolation based on Hiroshi Akima's 1970 algorithm.
///
/// Implements proactive resolution for `REF-BUG-MATH-005`, guarding against division by zero
/// when three or more consecutive points have identical slopes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AkimaSpline {
    /// Strictly increasing abscissae ($x_0 < x_1 < \dots < x_{n-1}$, $n \ge 5$).
    pub x: Vec<f64>,
    /// Ordinate values ($y_0, \dots, y_{n-1}$).
    pub y: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl AkimaSpline {
    /// Constructs an Akima spline from $(x, y)$ coordinate series ($n \ge 5$).
    ///
    /// # Errors
    /// Returns [`InterpolationError`] if `x.len() < 5`, `x.len() != y.len()`, or `x` is not strictly increasing.
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self, InterpolationError> {
        let n = x.len();
        if n < 5 {
            return Err(InterpolationError::InsufficientPoints {
                required: 5,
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

        let mut m = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            m[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }

        let m_minus_1 = 2.0 * m[0] - m[1];
        let m_minus_2 = 2.0 * m_minus_1 - m[0];
        let m_n = 2.0 * m[n - 2] - m[n - 3];
        let m_n_plus_1 = 2.0 * m_n - m[n - 2];

        let mut ext_m = Vec::with_capacity(n + 3);
        ext_m.push(m_minus_2);
        ext_m.push(m_minus_1);
        ext_m.extend_from_slice(&m);
        ext_m.push(m_n);
        ext_m.push(m_n_plus_1);

        let mut t = vec![0.0; n];
        for i in 0..n {
            let (m0, m1, m2, m3) = (ext_m[i], ext_m[i + 1], ext_m[i + 2], ext_m[i + 3]);
            let w1 = (m3 - m2).abs();
            let w2 = (m1 - m0).abs();
            let denominator = w1 + w2;

            // REF-BUG-MATH-005: Guard against zero denominator on collinear slopes
            if denominator < 1e-14 {
                t[i] = f64::midpoint(m1, m2);
            } else {
                t[i] = (w1 * m1 + w2 * m2) / denominator;
            }
        }

        let mut b_coeff = vec![0.0; n - 1];
        let mut c_coeff = vec![0.0; n - 1];
        let mut d_coeff = vec![0.0; n - 1];

        for i in 0..(n - 1) {
            let dx = x[i + 1] - x[i];
            let mi = m[i];
            let ti = t[i];
            let ti1 = t[i + 1];

            b_coeff[i] = ti;
            c_coeff[i] = (3.0 * mi - 2.0 * ti - ti1) / dx;
            d_coeff[i] = (ti + ti1 - 2.0 * mi) / (dx * dx);
        }

        Ok(Self {
            x,
            y,
            b: b_coeff,
            c: c_coeff,
            d: d_coeff,
        })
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
        let dx = query_x - self.x[i];
        Ok(self.y[i] + dx * (self.b[i] + dx * (self.c[i] + dx * self.d[i])))
    }
}
