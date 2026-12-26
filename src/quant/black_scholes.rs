// Copyright (c) 2026 the Sarita project authors
//
// black_scholes.rs
// sarita_math::quant
//
// Black-Scholes-Merton (1973) and Black-76 analytical European option pricing
// and first/second-order Greeks (Delta, Gamma, Theta, Vega, Rho, Vanna, Volga).

use serde::{Deserialize, Serialize};

use crate::distributions::{ContinuousDistribution, NormalDistribution};

/// Financial option contract style (`Call` vs. `Put`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OptionType {
    /// European Call option ($\max(S_T - K, 0)$).
    #[serde(rename = "Call")]
    Call,
    /// European Put option ($\max(K - S_T, 0)$).
    #[serde(rename = "Put")]
    Put,
}

/// First and second-order option price sensitivities (Greeks).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptionGreeks {
    /// Delta ($\Delta = \frac{\partial V}{\partial S}$): price sensitivity to underlying spot.
    pub delta: f64,
    /// Gamma ($\Gamma = \frac{\partial^2 V}{\partial S^2}$): Delta sensitivity to underlying spot.
    pub gamma: f64,
    /// Theta ($\Theta = -\frac{\partial V}{\partial T} / 365$): 1-calendar-day decay.
    pub theta: f64,
    /// Vega ($\mathcal{V} = \frac{\partial V}{\partial \sigma} / 100$): 1% volatility price change.
    pub vega: f64,
    /// Rho ($\rho = \frac{\partial V}{\partial r} / 100$): 1% interest rate price change.
    pub rho: f64,
    /// Vanna ($\frac{\partial^2 V}{\partial S \partial \sigma}$): Delta sensitivity to volatility.
    pub vanna: f64,
    /// Volga ($\frac{\partial^2 V}{\partial \sigma^2}$): Vega sensitivity to volatility.
    pub volga: f64,
}

impl OptionGreeks {
    /// Creates a new `OptionGreeks` record.
    #[must_use]
    pub const fn new(
        delta: f64,
        gamma: f64,
        theta: f64,
        vega: f64,
        rho: f64,
        vanna: f64,
        volga: f64,
    ) -> Self {
        Self {
            delta,
            gamma,
            theta,
            vega,
            rho,
            vanna,
            volga,
        }
    }
}

/// Black–Scholes–Merton (1973) analytical options and Greeks pricing engine.
#[derive(Debug, Clone, Copy)]
pub struct BlackScholes;

impl BlackScholes {
    /// Calculates the $d_1$ parameter for the Black–Scholes–Merton formula.
    #[must_use]
    pub fn d1(
        spot: f64,
        strike: f64,
        expiry: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        volatility: f64,
    ) -> f64 {
        if spot <= 0.0 || strike <= 0.0 || expiry <= 0.0 || volatility <= 0.0 {
            return 0.0;
        }
        let numerator = (spot / strike).ln()
            + (risk_free_rate - dividend_yield + 0.5 * volatility * volatility) * expiry;
        numerator / (volatility * expiry.sqrt())
    }

    /// Calculates the $d_2$ parameter ($d_2 = d_1 - \sigma \sqrt{T}$).
    #[must_use]
    pub fn d2(
        spot: f64,
        strike: f64,
        expiry: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        volatility: f64,
    ) -> f64 {
        Self::d1(
            spot,
            strike,
            expiry,
            risk_free_rate,
            dividend_yield,
            volatility,
        ) - volatility * expiry.max(0.0).sqrt()
    }

    /// Computes the Black–Scholes–Merton European option theoretical price.
    #[must_use]
    pub fn price(
        option_type: OptionType,
        spot: f64,
        strike: f64,
        expiry: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        volatility: f64,
    ) -> f64 {
        if spot <= 0.0 || strike <= 0.0 {
            return 0.0;
        }

        if expiry <= 1e-12 || volatility <= 1e-12 {
            let t_pos = expiry.max(0.0);
            let disc_s = spot * (-dividend_yield * t_pos).exp();
            let disc_k = strike * (-risk_free_rate * t_pos).exp();
            return match option_type {
                OptionType::Call => (disc_s - disc_k).max(0.0),
                OptionType::Put => (disc_k - disc_s).max(0.0),
            };
        }

        let d_one = Self::d1(
            spot,
            strike,
            expiry,
            risk_free_rate,
            dividend_yield,
            volatility,
        );
        let d_two = d_one - volatility * expiry.sqrt();
        let norm = NormalDistribution::STANDARD;

        let disc_s = spot * (-dividend_yield * expiry).exp();
        let disc_k = strike * (-risk_free_rate * expiry).exp();

        match option_type {
            OptionType::Call => disc_s * norm.cdf(d_one) - disc_k * norm.cdf(d_two),
            OptionType::Put => disc_k * norm.cdf(-d_two) - disc_s * norm.cdf(-d_one),
        }
    }

    /// Evaluates complete analytical first and second-order Greeks.
    #[must_use]
    pub fn greeks(
        option_type: OptionType,
        spot: f64,
        strike: f64,
        expiry: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        volatility: f64,
    ) -> OptionGreeks {
        if spot <= 0.0 || strike <= 0.0 || expiry <= 1e-12 || volatility <= 1e-12 {
            let delta = match option_type {
                OptionType::Call => {
                    if spot >= strike {
                        1.0
                    } else {
                        0.0
                    }
                }
                OptionType::Put => {
                    if spot <= strike {
                        -1.0
                    } else {
                        0.0
                    }
                }
            };
            return OptionGreeks::new(delta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }

        let sqrt_t = expiry.sqrt();
        let d_one = Self::d1(
            spot,
            strike,
            expiry,
            risk_free_rate,
            dividend_yield,
            volatility,
        );
        let d_two = d_one - volatility * sqrt_t;
        let norm = NormalDistribution::STANDARD;

        let pdf_d1 = norm.pdf(d_one);
        let exp_qt = (-dividend_yield * expiry).exp();
        let exp_rt = (-risk_free_rate * expiry).exp();

        let delta = match option_type {
            OptionType::Call => exp_qt * norm.cdf(d_one),
            OptionType::Put => exp_qt * (norm.cdf(d_one) - 1.0),
        };

        let gamma = (exp_qt * pdf_d1) / (spot * volatility * sqrt_t);

        let term1 = -(spot * exp_qt * pdf_d1 * volatility) / (2.0 * sqrt_t);
        let theta_annual = match option_type {
            OptionType::Call => {
                term1 - risk_free_rate * strike * exp_rt * norm.cdf(d_two)
                    + dividend_yield * spot * exp_qt * norm.cdf(d_one)
            }
            OptionType::Put => {
                term1 + risk_free_rate * strike * exp_rt * norm.cdf(-d_two)
                    - dividend_yield * spot * exp_qt * norm.cdf(-d_one)
            }
        };
        let theta = theta_annual / 365.0;

        let vega_annual = spot * exp_qt * sqrt_t * pdf_d1;
        let vega = vega_annual / 100.0;

        let rho_annual = match option_type {
            OptionType::Call => strike * expiry * exp_rt * norm.cdf(d_two),
            OptionType::Put => -strike * expiry * exp_rt * norm.cdf(-d_two),
        };
        let rho = rho_annual / 100.0;

        let vanna = -exp_qt * pdf_d1 * (d_two / volatility);
        let volga = vega_annual * (d_one * d_two / volatility);

        OptionGreeks::new(delta, gamma, theta, vega, rho, vanna, volga)
    }

    /// Computes the Black-76 option price on forward or futures contracts.
    #[must_use]
    pub fn price_black76(
        option_type: OptionType,
        forward: f64,
        strike: f64,
        expiry: f64,
        risk_free_rate: f64,
        volatility: f64,
    ) -> f64 {
        Self::price(
            option_type,
            forward,
            strike,
            expiry,
            risk_free_rate,
            risk_free_rate,
            volatility,
        )
    }
}
