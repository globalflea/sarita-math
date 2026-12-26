// Copyright (c) 2026 the Sarita project authors

//! Weighted discrete index sampling backed by `sarita-core` PRNG and prefix-sum indexing (`REF-BUG-MATH-004`).

use sarita_core::algorithms::Xoshiro256StarStar;
use sarita_core::collections::PrefixSumArray;

use crate::distributions::{DistributionError, special};

/// Kahan-compensated weighted index sampler (`REF-BUG-MATH-004`) integrated with `sarita-core`.
///
/// Eliminates floating-point accumulation drift in cumulative weight tables and clamps
/// the lookup index to `weights.len() - 1` so rounding overshoot never panics.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedSampler {
    cumulative_weights: Vec<f64>,
    prefix_sums: PrefixSumArray,
    total_weight: f64,
}

impl WeightedSampler {
    /// Constructs a `WeightedSampler` from non-negative weights using Kahan summation (`REF-BUG-MATH-004`).
    ///
    /// # Errors
    /// Returns [`DistributionError::InvalidParameter`] if `weights` is empty, contains negative/NaN values,
    /// or sums to zero.
    pub fn new(weights: &[f64]) -> Result<Self, DistributionError> {
        if weights.is_empty() {
            return Err(DistributionError::InvalidParameter(
                "weights must not be empty".to_string(),
            ));
        }
        let mut cumulative = Vec::with_capacity(weights.len());
        let mut sum = 0.0;
        let mut compensation = 0.0;
        for &w in weights {
            if !w.is_finite() || w < 0.0 {
                return Err(DistributionError::InvalidParameter(
                    "weights must be non-negative and finite".to_string(),
                ));
            }
            let y = w - compensation;
            let t = sum + y;
            compensation = (t - sum) - y;
            sum = t;
            cumulative.push(sum);
        }
        if sum <= 0.0 {
            return Err(DistributionError::InvalidParameter(
                "total weight must be strictly positive".to_string(),
            ));
        }
        let prefix_sums = PrefixSumArray::new(weights);
        Ok(Self {
            cumulative_weights: cumulative,
            prefix_sums,
            total_weight: sum,
        })
    }

    /// Number of discrete weight bins.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cumulative_weights.len()
    }

    /// Whether the sampler has zero bins.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cumulative_weights.is_empty()
    }

    /// Total Kahan-compensated weight across all bins.
    #[must_use]
    pub fn total_weight(&self) -> f64 {
        self.total_weight
    }

    /// Returns the underlying `sarita_core::collections::PrefixSumArray` view.
    #[must_use]
    pub fn prefix_sums(&self) -> &PrefixSumArray {
        &self.prefix_sums
    }

    /// Maps a uniform variate `u in [0, 1]` to a sampled index in `0..weights.len()`,
    /// clamping to the final index if floating-point rounding causes `u * total_weight` to exceed the last bin (`REF-BUG-MATH-004`).
    #[must_use]
    pub fn sample_with_uniform(&self, u: f64) -> usize {
        let target = u.clamp(0.0, 1.0) * self.total_weight;
        let idx = self.cumulative_weights.partition_point(|&cum| cum < target);
        idx.min(self.cumulative_weights.len() - 1)
    }

    /// Draws a random index using a caller-supplied `sarita_core::algorithms::Xoshiro256StarStar` PRNG.
    #[must_use]
    pub fn sample_with_rng(&self, rng: &mut Xoshiro256StarStar) -> usize {
        self.sample_with_uniform(rng.next_f64())
    }

    /// Draws a random index according to the configured weights.
    #[must_use]
    pub fn sample_index(&self) -> usize {
        self.sample_with_uniform(special::next_uniform_open())
    }
}
