// Copyright (c) 2026 the Sarita project authors
//
// mod.rs
// sarita_math::distributions
//
// Continuous probability distributions, analytical PDF/CDF/quantile traits,
// and Kahan-compensated weighted discrete sampling (`REF-BUG-MATH-004`).

/// Exponential distribution ($\operatorname{Exp}(\lambda)$).
pub mod exponential;
/// Gaussian / Normal distribution ($\mathcal{N}(\mu, \sigma^2)$).
pub mod normal;
/// Pure safe-Rust special functions (`erf`, `erfc`, `ln_gamma`, `tgamma`, `regularized_incomplete_beta`).
pub mod special;
/// Student's t-distribution ($t(\nu)$).
pub mod students_t;
/// Continuous uniform distribution ($\mathcal{U}(a, b)$).
pub mod uniform;
/// Weibull distribution ($\operatorname{Weibull}(k, \lambda)$).
pub mod weibull;

use thiserror::Error;

pub use crate::stats::sampling::WeightedSampler;
pub use exponential::ExponentialDistribution;
pub use normal::NormalDistribution;
pub use students_t::StudentsTDistribution;
pub use uniform::UniformDistribution;
pub use weibull::WeibullDistribution;

/// Errors returned by statistical distributions.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum DistributionError {
    /// A distribution parameter was out of its mathematically valid domain.
    #[error("invalid distribution parameter: {0}")]
    InvalidParameter(String),

    /// A probability value passed to a quantile function was outside $(0, 1)$.
    #[error("invalid probability {0}: must lie in valid quantile domain")]
    InvalidProbability(f64),
}

/// Trait defining the analytical contracts for continuous probability distributions.
pub trait ContinuousDistribution {
    /// Expected value (`E[X]`).
    fn mean(&self) -> f64;

    /// Variance (`Var(X) = E[(X - mu)^2]`).
    fn variance(&self) -> f64;

    /// Standard deviation ($\sigma = \sqrt{\operatorname{Var}(X)}$).
    fn standard_deviation(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Differential (Shannon) entropy $h(X) = -\int f(x) \ln f(x)\,dx$ in nats.
    fn entropy(&self) -> f64;

    /// Evaluates the probability density function (PDF) at value `x`.
    fn pdf(&self, x: f64) -> f64;

    /// Natural log of the density, $\ln f(x)$ (`-inf` outside the support).
    ///
    /// The default is `pdf(x).ln()`; implementations override it with a direct formula that
    /// stays finite where the density itself underflows.
    fn log_pdf(&self, x: f64) -> f64 {
        self.pdf(x).ln()
    }

    /// Evaluates the cumulative distribution function (CDF) at value `x` ($P(X \le x)$).
    fn cdf(&self, x: f64) -> f64;

    /// Evaluates the quantile function (inverse CDF / PPF) for cumulative probability `p`.
    ///
    /// # Errors
    /// Returns [`DistributionError::InvalidProbability`] if `p` is outside the distribution's valid domain.
    fn quantile(&self, p: f64) -> Result<f64, DistributionError>;

    /// Generates a pseudo-random sample drawn from this distribution.
    fn sample(&self) -> f64;
}
