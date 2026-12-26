// Copyright (c) 2026 the Sarita project authors
//
// uniform.rs
// sarita_math::distributions
//
// Continuous uniform distribution (U(a, b)).

use serde::{Deserialize, Serialize};

use super::special::next_uniform_open;
use super::{ContinuousDistribution, DistributionError};

/// Continuous uniform distribution ($\mathcal{U}(a, b)$).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UniformDistribution {
    /// Lower bound ($a$).
    pub lower: f64,
    /// Upper bound ($b > a$).
    pub upper: f64,
}

impl UniformDistribution {
    /// Standard uniform distribution on $[0, 1]$.
    pub const STANDARD: Self = Self {
        lower: 0.0,
        upper: 1.0,
    };

    /// Creates a continuous uniform distribution with bounds $a < b$.
    #[must_use]
    pub fn new(lower: f64, upper: f64) -> Option<Self> {
        if upper <= lower || lower.is_nan() || upper.is_nan() {
            return None;
        }
        Some(Self { lower, upper })
    }

    /// Standard uniform distribution on $[0, 1]$.
    #[must_use]
    pub const fn standard() -> Self {
        Self::STANDARD
    }
}

impl ContinuousDistribution for UniformDistribution {
    fn mean(&self) -> f64 {
        f64::midpoint(self.lower, self.upper)
    }

    fn variance(&self) -> f64 {
        let diff = self.upper - self.lower;
        (diff * diff) / 12.0
    }

    fn entropy(&self) -> f64 {
        (self.upper - self.lower).ln()
    }

    fn pdf(&self, x: f64) -> f64 {
        if x < self.lower || x > self.upper {
            0.0
        } else {
            1.0 / (self.upper - self.lower)
        }
    }

    fn log_pdf(&self, x: f64) -> f64 {
        if x < self.lower || x > self.upper {
            f64::NEG_INFINITY
        } else {
            -(self.upper - self.lower).ln()
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        if x < self.lower {
            0.0
        } else if x > self.upper {
            1.0
        } else {
            (x - self.lower) / (self.upper - self.lower)
        }
    }

    fn quantile(&self, p: f64) -> Result<f64, DistributionError> {
        if !(0.0..=1.0).contains(&p) {
            return Err(DistributionError::InvalidProbability(p));
        }
        Ok(self.lower + p * (self.upper - self.lower))
    }

    fn sample(&self) -> f64 {
        let u = next_uniform_open();
        self.lower + u * (self.upper - self.lower)
    }
}
