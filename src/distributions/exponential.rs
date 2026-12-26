// Copyright (c) 2026 the Sarita project authors
//
// exponential.rs
// sarita_math::distributions
//
// Exponential continuous probability distribution (Exp(lambda)).

use serde::{Deserialize, Serialize};

use super::special::next_uniform_open;
use super::{ContinuousDistribution, DistributionError};

/// Exponential continuous probability distribution ($\operatorname{Exp}(\lambda)$).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExponentialDistribution {
    /// Rate parameter ($\lambda > 0$).
    pub rate: f64,
}

impl ExponentialDistribution {
    /// Creates an Exponential distribution with rate $\lambda > 0$.
    #[must_use]
    pub fn new(rate: f64) -> Option<Self> {
        if rate <= 0.0 || rate.is_nan() {
            return None;
        }
        Some(Self { rate })
    }
}

impl ContinuousDistribution for ExponentialDistribution {
    fn mean(&self) -> f64 {
        1.0 / self.rate
    }

    fn variance(&self) -> f64 {
        1.0 / (self.rate * self.rate)
    }

    fn entropy(&self) -> f64 {
        1.0 - self.rate.ln()
    }

    fn pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            return 0.0;
        }
        self.rate * (-self.rate * x).exp()
    }

    fn log_pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            return f64::NEG_INFINITY;
        }
        self.rate.ln() - self.rate * x
    }

    fn cdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            return 0.0;
        }
        1.0 - (-self.rate * x).exp()
    }

    fn quantile(&self, p: f64) -> Result<f64, DistributionError> {
        if !(p > 0.0 && p < 1.0) {
            return Err(DistributionError::InvalidProbability(p));
        }
        Ok(-(1.0 - p).ln() / self.rate)
    }

    fn sample(&self) -> f64 {
        let u = next_uniform_open();
        -u.ln() / self.rate
    }
}
