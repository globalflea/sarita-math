// Copyright (c) 2026 the Sarita project authors
//
// implied_volatility.rs
// sarita_math::quant
//
// Fast implied volatility root-finding engine for European options using
// Brenner-Subrahmanyam initial estimation paired with bracketed Newton-Raphson
// and bisection fallback.

use std::f64::consts::PI;

use super::black_scholes::{BlackScholes, OptionType};

/// Fast implied volatility root-finding engine for options pricing.
#[derive(Debug, Clone, Copy)]
pub struct ImpliedVolatility;

impl ImpliedVolatility {
    /// Solves for the Black–Scholes implied volatility $\sigma$ given an observed market price.
    ///
    /// Uses Brenner–Subrahmanyam initial estimation paired with bracketed Newton–Raphson
    /// and bisection fallback, achieving machine precision in 3–6 iterations.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        option_type: OptionType,
        target_price: f64,
        spot: f64,
        strike: f64,
        expiry: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        max_iterations: usize,
        tolerance: f64,
    ) -> Option<f64> {
        if spot <= 0.0 || strike <= 0.0 || expiry <= 1e-10 || target_price <= 0.0 {
            return None;
        }

        let disc_s = spot * (-dividend_yield * expiry).exp();
        let disc_k = strike * (-risk_free_rate * expiry).exp();

        let intrinsic = match option_type {
            OptionType::Call => (disc_s - disc_k).max(0.0),
            OptionType::Put => (disc_k - disc_s).max(0.0),
        };
        if target_price < intrinsic - tolerance {
            return None;
        }

        let upper_bound = match option_type {
            OptionType::Call => disc_s,
            OptionType::Put => disc_k,
        };
        if target_price > upper_bound + tolerance {
            return None;
        }

        if (target_price - intrinsic).abs() < tolerance {
            return Some(0.0);
        }

        let mut sigma = Self::estimate_initial_vol(target_price, disc_s, expiry);
        let mut low_vol = 1e-4_f64;
        let mut high_vol = 10.0_f64;

        for _ in 0..max_iterations {
            let p = BlackScholes::price(
                option_type,
                spot,
                strike,
                expiry,
                risk_free_rate,
                dividend_yield,
                sigma,
            );
            let diff = p - target_price;

            if diff.abs() < tolerance {
                return Some(sigma);
            }

            if diff < 0.0 {
                low_vol = low_vol.max(sigma);
            } else {
                high_vol = high_vol.min(sigma);
            }

            let vega = BlackScholes::greeks(
                option_type,
                spot,
                strike,
                expiry,
                risk_free_rate,
                dividend_yield,
                sigma,
            )
            .vega
                * 100.0;

            if vega > 1e-12 {
                let candidate = sigma - diff / vega;
                if candidate > low_vol && candidate < high_vol {
                    sigma = candidate;
                    continue;
                }
            }

            sigma = f64::midpoint(low_vol, high_vol);
            if (high_vol - low_vol) < tolerance {
                break;
            }
        }

        Some(sigma)
    }

    fn estimate_initial_vol(target_price: f64, disc_s: f64, expiry: f64) -> f64 {
        let est = (2.0 * PI).sqrt() * (target_price / disc_s) / expiry.sqrt();
        est.clamp(0.05, 3.0)
    }
}
