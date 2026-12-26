// Copyright (c) 2026 the Sarita project authors
//
// students_t.rs
// sarita_math::distributions
//
// Student's t-distribution (t(nu)) with domain-guarded variance (`REF-BUG-MATH-002`)
// and exact incomplete-beta CDF + Newton-refined quantile (`REF-BUG-MATH-008`).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::normal::NormalDistribution;
use super::special::{digamma, ln_gamma, regularized_incomplete_beta};
use super::{ContinuousDistribution, DistributionError};

/// Student's t-distribution ($t(\nu)$).
///
/// Implements proactive resolutions for:
/// - `REF-BUG-MATH-002`: mathematically sound variance bounds when $\nu \le 2.0$.
/// - `REF-BUG-MATH-008`: exact regularized incomplete-beta CDF $I_{\frac{\nu}{\nu+x^2}}(\nu/2, 1/2)$
///   and Newton–Raphson quantile refinement so `cdf` and `quantile` are true analytical inverses for all $\nu > 0$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StudentsTDistribution {
    /// Degrees of freedom ($\nu > 0$).
    pub degrees_of_freedom: f64,
}

impl StudentsTDistribution {
    /// Creates a Student's t-distribution with degrees of freedom $\nu > 0$.
    #[must_use]
    pub fn new(degrees_of_freedom: f64) -> Option<Self> {
        if degrees_of_freedom <= 0.0 || degrees_of_freedom.is_nan() {
            return None;
        }
        Some(Self { degrees_of_freedom })
    }

    /// Quantile for $p \in (0, 0.5)$ (result $\le 0$).
    ///
    /// Closed forms for $\nu = 1, 2$; otherwise a Cornish–Fisher start refined by Newton steps that
    /// are kept inside a sign-change bracket (bisection, geometric when the bracket spans decades),
    /// stopping on a *relative* CDF residual so tiny tail probabilities are resolved (`REF-BUG-MATH-008`).
    fn lower_tail_quantile(self, p: f64) -> f64 {
        let nu = self.degrees_of_freedom;
        if (nu - 1.0).abs() < 1e-14 {
            return -1.0 / (PI * p).tan();
        }
        if (nu - 2.0).abs() < 1e-14 {
            return (2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt();
        }

        let z = NormalDistribution::standard_normal_quantile(p);
        let z2 = z * z;
        let term1 = (z2 * z + z) / (4.0 * nu);
        let term2 = (5.0 * z2 * z2 * z + 16.0 * z2 * z + 3.0 * z) / (96.0 * nu * nu);
        let guess = z + term1 + term2;
        let mut x = if guess.is_finite() && guess < 0.0 {
            guess
        } else {
            -1.0
        };

        // Bracket [lo, hi] with cdf(lo) <= p <= cdf(hi); hi = 0 has cdf 0.5 > p.
        let mut hi = 0.0_f64;
        let mut lo = x.min(-1.0);
        while self.cdf(lo) > p && lo.is_finite() {
            hi = lo;
            lo *= 2.0;
        }
        if !lo.is_finite() {
            return f64::NEG_INFINITY;
        }
        if !(lo..=hi).contains(&x) {
            x = f64::midpoint(lo, hi);
        }

        for _ in 0..200 {
            let residual = self.cdf(x) - p;
            if residual.abs() <= 4.0 * f64::EPSILON * p {
                break;
            }
            if residual > 0.0 {
                hi = x;
            } else {
                lo = x;
            }
            let newton = x - residual / self.pdf(x);
            let next = if newton.is_finite() && newton > lo && newton < hi {
                newton
            } else if hi < 0.0 && lo / hi > 4.0 {
                -(lo * hi).sqrt()
            } else {
                f64::midpoint(lo, hi)
            };
            if (next - x).abs() <= 2.0 * f64::EPSILON * x.abs() {
                x = next;
                break;
            }
            x = next;
        }
        x
    }
}

impl ContinuousDistribution for StudentsTDistribution {
    fn mean(&self) -> f64 {
        if self.degrees_of_freedom > 1.0 {
            0.0
        } else {
            f64::NAN
        }
    }

    fn variance(&self) -> f64 {
        if self.degrees_of_freedom > 2.0 {
            self.degrees_of_freedom / (self.degrees_of_freedom - 2.0)
        } else if self.degrees_of_freedom > 1.0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    }

    fn entropy(&self) -> f64 {
        // (ν+1)/2 [ψ((ν+1)/2) − ψ(ν/2)] + ln(√ν · B(ν/2, 1/2))
        let nu = self.degrees_of_freedom;
        let (a, b) = (0.5 * nu, f64::midpoint(nu, 1.0));
        let ln_beta = ln_gamma(a) + ln_gamma(0.5) - ln_gamma(b);
        b * (digamma(b) - digamma(a)) + 0.5 * nu.ln() + ln_beta
    }

    fn pdf(&self, x: f64) -> f64 {
        self.log_pdf(x).exp()
    }

    fn log_pdf(&self, x: f64) -> f64 {
        let nu = self.degrees_of_freedom;
        let half_nu_plus_one = f64::midpoint(nu, 1.0);
        let log_coef = ln_gamma(half_nu_plus_one) - (0.5 * (nu * PI).ln() + ln_gamma(nu * 0.5));
        log_coef - half_nu_plus_one * ((x * x) / nu).ln_1p()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x == 0.0 {
            return 0.5;
        }
        if x.is_infinite() {
            return if x.is_sign_positive() { 1.0 } else { 0.0 };
        }
        let nu = self.degrees_of_freedom;
        let t = nu / (nu + x * x);
        let ibeta = regularized_incomplete_beta(t, 0.5 * nu, 0.5);
        if x > 0.0 {
            1.0 - 0.5 * ibeta
        } else {
            0.5 * ibeta
        }
    }

    fn quantile(&self, p: f64) -> Result<f64, DistributionError> {
        if !(p > 0.0 && p < 1.0) {
            return Err(DistributionError::InvalidProbability(p));
        }
        if p == 0.5 {
            return Ok(0.0);
        }
        // Symmetry: solve in the lower tail so the target probability keeps full relative precision.
        if p > 0.5 {
            return Ok(-self.lower_tail_quantile(1.0 - p));
        }
        Ok(self.lower_tail_quantile(p))
    }

    fn sample(&self) -> f64 {
        let z = NormalDistribution::STANDARD.sample();
        let nu = self.degrees_of_freedom;
        let int_nu = nu as usize;
        let chi_sq = if (int_nu as f64 - nu).abs() < 1e-12 && int_nu <= 100 {
            let mut sum = 0.0;
            for _ in 0..int_nu {
                let norm = NormalDistribution::STANDARD.sample();
                sum += norm * norm;
            }
            sum
        } else {
            let norm = NormalDistribution::STANDARD.sample();
            let term = 1.0 - 2.0 / (9.0 * nu) + norm * (2.0 / (9.0 * nu)).sqrt();
            nu * term * term * term
        };
        z / (chi_sq.max(1e-15) / nu).sqrt()
    }
}
