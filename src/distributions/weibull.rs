// Copyright (c) 2026 the Sarita project authors
//
// weibull.rs
// sarita_math::distributions
//
// Weibull continuous probability distribution (Weibull(k, lambda))
// with shape k <= 1 mode guard (`REF-BUG-MATH-001`).

use serde::{Deserialize, Serialize};

use super::special::{next_uniform_open, tgamma};
use super::{ContinuousDistribution, DistributionError};

/// Weibull continuous probability distribution ($\operatorname{Weibull}(k, \lambda)$).
///
/// Implements proactive resolution for `REF-BUG-MATH-001`, eliminating `NaN`
/// values in mode calculation when shape parameter $k \le 1.0$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WeibullDistribution {
    /// Shape parameter ($k > 0$).
    pub shape: f64,
    /// Scale parameter ($\lambda > 0$).
    pub scale: f64,
}

impl WeibullDistribution {
    /// Creates a Weibull distribution with shape $k > 0$ and scale $\lambda > 0$.
    #[must_use]
    pub fn new(shape: f64, scale: f64) -> Option<Self> {
        if shape <= 0.0 || scale <= 0.0 || shape.is_nan() || scale.is_nan() {
            return None;
        }
        Some(Self { shape, scale })
    }

    /// Mode of the distribution, guarding against `NaN` when $k \le 1.0$ (`REF-BUG-MATH-001`).
    #[must_use]
    pub fn mode(&self) -> f64 {
        if self.shape <= 1.0 {
            0.0
        } else {
            self.scale * ((self.shape - 1.0) / self.shape).powf(1.0 / self.shape)
        }
    }
}

impl ContinuousDistribution for WeibullDistribution {
    fn mean(&self) -> f64 {
        self.scale * tgamma(1.0 + 1.0 / self.shape)
    }

    fn variance(&self) -> f64 {
        let g1 = tgamma(1.0 + 1.0 / self.shape);
        let g2 = tgamma(1.0 + 2.0 / self.shape);
        self.scale * self.scale * (g2 - g1 * g1)
    }

    fn entropy(&self) -> f64 {
        // γ(1 − 1/k) + ln(λ/k) + 1, γ = Euler–Mascheroni constant
        const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
        EULER_GAMMA * (1.0 - 1.0 / self.shape) + (self.scale / self.shape).ln() + 1.0
    }

    fn log_pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return self.pdf(0.0).ln();
        }
        let z = x / self.scale;
        (self.shape / self.scale).ln() + (self.shape - 1.0) * z.ln() - z.powf(self.shape)
    }

    fn pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            return 0.0;
        }
        if x == 0.0 {
            if self.shape < 1.0 {
                return f64::INFINITY;
            }
            if (self.shape - 1.0).abs() < f64::EPSILON {
                return 1.0 / self.scale;
            }
            return 0.0;
        }
        let z = x / self.scale;
        let term1 = (self.shape / self.scale) * z.powf(self.shape - 1.0);
        let term2 = (-z.powf(self.shape)).exp();
        term1 * term2
    }

    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let z = x / self.scale;
        1.0 - (-z.powf(self.shape)).exp()
    }

    fn quantile(&self, p: f64) -> Result<f64, DistributionError> {
        if !(p > 0.0 && p < 1.0) {
            return Err(DistributionError::InvalidProbability(p));
        }
        Ok(self.scale * (-(1.0 - p).ln()).powf(1.0 / self.shape))
    }

    fn sample(&self) -> f64 {
        let u = next_uniform_open();
        self.scale * (-u.ln()).powf(1.0 / self.shape)
    }
}
