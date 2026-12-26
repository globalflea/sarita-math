// Copyright (c) 2026 the Sarita project authors
//
// yield_curve.rs
// sarita_math::quant
//
// Continuous or Akima-interpolated term structure of zero-coupon interest rates,
// discount factors, and instantaneous/period forward rates.

use serde::{Deserialize, Serialize};

use crate::interpolation::{AkimaSpline, InterpolationError};

/// Continuous or interpolated term structure of interest rates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YieldCurve {
    /// Strictly increasing maturity tenors in years.
    pub maturities: Vec<f64>,
    /// Zero-coupon annualized continuously compounded interest rates.
    pub zero_rates: Vec<f64>,
    spline: Option<AkimaSpline>,
}

impl YieldCurve {
    /// Initializes a constant flat-forward yield curve.
    #[must_use]
    pub fn from_flat_rate(flat_rate: f64) -> Self {
        Self {
            maturities: vec![0.0, 30.0],
            zero_rates: vec![flat_rate, flat_rate],
            spline: None,
        }
    }

    /// Initializes a zero-coupon yield curve with discrete maturity tenors and rates.
    ///
    /// Uses an [`AkimaSpline`] automatically when `maturities.len() >= 5` to eliminate overshoot.
    ///
    /// # Errors
    /// Returns [`InterpolationError`] if `maturities` is empty, lengths differ, or tenors are not strictly increasing.
    pub fn new(maturities: Vec<f64>, zero_rates: Vec<f64>) -> Result<Self, InterpolationError> {
        if maturities.is_empty() || maturities.len() != zero_rates.len() {
            return Err(InterpolationError::InsufficientPoints {
                required: 1,
                actual: maturities.len(),
            });
        }
        for i in 0..(maturities.len() - 1) {
            if maturities[i + 1] <= maturities[i]
                || maturities[i + 1].is_nan()
                || maturities[i].is_nan()
            {
                return Err(InterpolationError::NonMonotonicCoordinates);
            }
        }
        let spline = if maturities.len() >= 5 {
            Some(AkimaSpline::new(maturities.clone(), zero_rates.clone())?)
        } else {
            None
        };
        Ok(Self {
            maturities,
            zero_rates,
            spline,
        })
    }

    /// Evaluates the zero-coupon annualized interest rate at maturity $t$.
    #[must_use]
    pub fn zero_rate(&self, t: f64) -> f64 {
        let first_rate = self.zero_rates.first().copied().unwrap_or(0.0);
        let last_rate = self.zero_rates.last().copied().unwrap_or(0.0);
        if t <= 0.0 || t <= self.maturities.first().copied().unwrap_or(0.0) {
            return first_rate;
        }
        if t >= self.maturities.last().copied().unwrap_or(0.0) {
            return last_rate;
        }

        if let Some(ref sp) = self.spline
            && let Ok(val) = sp.evaluate(t)
        {
            return val;
        }

        for i in 0..(self.maturities.len() - 1) {
            if t >= self.maturities[i] && t <= self.maturities[i + 1] {
                let frac = (t - self.maturities[i]) / (self.maturities[i + 1] - self.maturities[i]);
                return self.zero_rates[i] + frac * (self.zero_rates[i + 1] - self.zero_rates[i]);
            }
        }
        last_rate
    }

    /// Evaluates the continuous discount factor $P(0, t) = e^{-r(t) \cdot t}$.
    #[must_use]
    pub fn discount_factor(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 1.0;
        }
        let r = self.zero_rate(t);
        (-r * t).exp()
    }

    /// Computes the continuously compounded forward rate between times $t_1$ and $t_2$.
    #[must_use]
    pub fn forward_rate(&self, t1: f64, t2: f64) -> f64 {
        if t2 <= t1 {
            return self.zero_rate(t1);
        }
        let r1 = self.zero_rate(t1);
        let r2 = self.zero_rate(t2);
        (r2 * t2 - r1 * t1) / (t2 - t1)
    }
}
