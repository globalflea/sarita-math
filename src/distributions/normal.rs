// Copyright (c) 2026 the Sarita project authors
//
// normal.rs
// sarita_math::distributions
//
// Gaussian / Normal continuous probability distribution (N(mu, sigma^2))
// with Acklam + Halley quantile inversion to full IEEE-754 double precision.

use std::f64::consts::{PI, SQRT_2};

use serde::{Deserialize, Serialize};

use super::special::{erfc, next_uniform_open};
use super::{ContinuousDistribution, DistributionError};

/// Gaussian / Normal continuous probability distribution ($\mathcal{N}(\mu, \sigma^2)$).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalDistribution {
    /// Arithmetic mean ($\mu$).
    pub mean: f64,
    /// Standard deviation ($\sigma > 0$).
    pub standard_deviation: f64,
}

impl NormalDistribution {
    /// Standard normal distribution ($\mathcal{N}(0, 1)$).
    pub const STANDARD: Self = Self {
        mean: 0.0,
        standard_deviation: 1.0,
    };

    /// Creates a new `NormalDistribution` with specified `mean` and `standard_deviation` ($\sigma > 0$).
    #[must_use]
    pub fn new(mean: f64, standard_deviation: f64) -> Option<Self> {
        if standard_deviation <= 0.0 || standard_deviation.is_nan() || mean.is_nan() {
            return None;
        }
        Some(Self {
            mean,
            standard_deviation,
        })
    }

    /// Standard normal distribution ($\mathcal{N}(0, 1)$).
    #[must_use]
    pub const fn standard() -> Self {
        Self::STANDARD
    }

    /// Acklam's rational approximation refined with one Halley step to full IEEE-754 double precision ($< 10^{-15}$).
    #[must_use]
    pub(crate) fn standard_normal_quantile(p: f64) -> f64 {
        const A: [f64; 6] = [
            -3.969_683_028_665_376e1,
            2.209_460_984_245_205e2,
            -2.759_285_104_469_687e2,
            1.383_577_518_672_69e2,
            -3.066_479_806_614_716e1,
            2.506_628_277_459_239,
        ];
        const B: [f64; 5] = [
            -5.447_609_879_822_406e1,
            1.615_858_368_580_409e2,
            -1.556_989_798_598_866e2,
            6.680_131_188_771_972e1,
            -1.328_068_155_288_572e1,
        ];
        const C: [f64; 6] = [
            -7.784_894_002_430_293e-3,
            -3.223_964_580_411_365e-1,
            -2.400_758_277_161_838,
            -2.549_732_539_343_734,
            4.374_664_141_464_968,
            2.938_163_982_698_783,
        ];
        const D: [f64; 4] = [
            7.784_695_709_041_462e-3,
            3.224_671_290_700_398e-1,
            2.445_134_137_142_996,
            3.754_408_661_907_416,
        ];

        // Work in the lower tail (p <= 0.5) and mirror, so the Halley residual is computed
        // against an accurately representable small probability. `1 - p` is exact for p > 0.5.
        if p > 0.5 {
            return -Self::standard_normal_quantile(1.0 - p);
        }
        let p_low = 0.02425;

        let mut z = if p < p_low {
            let q = (-2.0 * p.ln()).sqrt();
            (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
                / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
        } else {
            let q = p - 0.5;
            let r = q * q;
            (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
                / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
        };

        // Halley refinement on the cancellation-free lower-tail CDF.
        let e = Self::standard_cdf(z) - p;
        let u = e * (2.0 * PI).sqrt() * (0.5 * z * z).exp();
        z -= u / (1.0 + 0.5 * z * u);
        z
    }

    /// Standard normal CDF $\Phi(z) = \tfrac12 \operatorname{erfc}(-z/\sqrt2)$, accurate in both tails.
    #[must_use]
    pub(crate) fn standard_cdf(z: f64) -> f64 {
        if z <= 0.0 {
            0.5 * erfc(-z / SQRT_2)
        } else {
            1.0 - 0.5 * erfc(z / SQRT_2)
        }
    }
}

impl ContinuousDistribution for NormalDistribution {
    fn mean(&self) -> f64 {
        self.mean
    }

    fn variance(&self) -> f64 {
        self.standard_deviation * self.standard_deviation
    }

    fn standard_deviation(&self) -> f64 {
        self.standard_deviation
    }

    fn entropy(&self) -> f64 {
        // ½ ln(2πe σ²)
        0.5 * (2.0 * PI * std::f64::consts::E).ln() + self.standard_deviation.ln()
    }

    fn pdf(&self, x: f64) -> f64 {
        let diff = x - self.mean;
        let exponent = -0.5 * (diff * diff) / self.variance();
        let normalizer = self.standard_deviation * (2.0 * PI).sqrt();
        exponent.exp() / normalizer
    }

    fn log_pdf(&self, x: f64) -> f64 {
        let z = (x - self.mean) / self.standard_deviation;
        -0.5 * z * z - self.standard_deviation.ln() - 0.5 * (2.0 * PI).ln()
    }

    fn cdf(&self, x: f64) -> f64 {
        Self::standard_cdf((x - self.mean) / self.standard_deviation)
    }

    fn quantile(&self, p: f64) -> Result<f64, DistributionError> {
        if !(p > 0.0 && p < 1.0) {
            return Err(DistributionError::InvalidProbability(p));
        }
        let z = Self::standard_normal_quantile(p);
        Ok(self.mean + self.standard_deviation * z)
    }

    fn sample(&self) -> f64 {
        let u1 = next_uniform_open();
        let u2 = next_uniform_open();
        let z0 = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        self.mean + self.standard_deviation * z0
    }
}
