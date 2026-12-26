// Copyright (c) 2026 the Sarita project authors
//
// bond_analytics.rs
// sarita_math::quant
//
// Fixed-coupon debt instrument pricing (dirty / clean / accrued), bracketed
// yield to maturity (YTM), Macaulay duration, Modified duration, and convexity.
//
// Conventions: settlement is at t = 0; coupon dates are rolled back from maturity in steps
// of 1/m years, so a maturity that is not a whole number of periods produces a short first
// (stub) period. Cash flows are discounted with the street convention
// (1 + y/m)^(-m t) using fractional exponents, and accrued interest is linear in the elapsed
// fraction of the current coupon period. Price, duration and convexity all use the same
// cash-flow times, so `modified_duration == -P'(y) / P` for the dirty price P.

use serde::{Deserialize, Serialize};

/// Fixed-coupon debt instrument pricing and sensitivity analytics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FixedRateBond {
    /// Par / principal redemption value at maturity (typically `100.0`).
    pub face_value: f64,
    /// Annualized coupon rate (e.g., `0.05` for 5%).
    pub coupon_rate: f64,
    /// Coupon payment frequency per year (e.g., `2` for semi-annual).
    pub frequency: usize,
    /// Time to maturity in years (from settlement).
    pub maturity_years: f64,
}

impl FixedRateBond {
    /// Creates a new `FixedRateBond` (frequency is clamped to at least 1, maturity to at least 0.01 years).
    #[must_use]
    pub fn new(face_value: f64, coupon_rate: f64, frequency: usize, maturity_years: f64) -> Self {
        Self {
            face_value,
            coupon_rate,
            frequency: frequency.max(1),
            maturity_years: maturity_years.max(0.01),
        }
    }

    fn periods_per_year(&self) -> f64 {
        self.frequency.max(1) as f64
    }

    fn periodic_coupon(&self) -> f64 {
        self.face_value * self.coupon_rate / self.periods_per_year()
    }

    /// Remaining coupon times in years (ascending), rolled back from maturity in steps of `1/m`.
    fn coupon_times(&self) -> Vec<f64> {
        let m = self.periods_per_year();
        let t_mat = self.maturity_years.max(0.0);
        // Tolerance so that e.g. 2.0 years * 2 = 4 periods is not rounded up to 5.
        let count = (t_mat * m - 1e-9).ceil().max(1.0) as usize;
        (0..count)
            .map(|k| t_mat - ((count - 1 - k) as f64) / m)
            .collect()
    }

    /// Calls `visit(t, cash_flow, discount_factor)` for every remaining cash flow (coupons, then redemption).
    fn for_each_cash_flow(&self, ytm: f64, mut visit: impl FnMut(f64, f64, f64)) {
        let m = self.periods_per_year();
        let base = 1.0 + ytm / m;
        let coupon = self.periodic_coupon();
        for t in self.coupon_times() {
            visit(t, coupon, base.powf(-m * t));
        }
        let t_mat = self.maturity_years;
        visit(t_mat, self.face_value, base.powf(-m * t_mat));
    }

    /// Accrued interest at settlement: the coupon times the elapsed fraction of the current period.
    #[must_use]
    pub fn accrued_interest(&self) -> f64 {
        let m = self.periods_per_year();
        let first = self.coupon_times().first().copied().unwrap_or(0.0);
        let elapsed_fraction = (1.0 - first * m).clamp(0.0, 1.0);
        self.periodic_coupon() * elapsed_fraction
    }

    /// Full (dirty) price: the present value of all remaining cash flows at yield `ytm`.
    #[must_use]
    pub fn dirty_price(&self, ytm: f64) -> f64 {
        let mut price = 0.0;
        self.for_each_cash_flow(ytm, |_, cf, df| price += cf * df);
        price
    }

    /// Clean price: dirty price minus accrued interest. Equal to the dirty price on a coupon date.
    #[must_use]
    pub fn clean_price(&self, ytm: f64) -> f64 {
        self.dirty_price(ytm) - self.accrued_interest()
    }

    /// Solves for the annualized yield to maturity matching an observed clean price.
    ///
    /// Bracketed Newton–Raphson with bisection fallback on `(-m, ∞)`, where `m` is the coupon
    /// frequency (so the discount base `1 + y/m` stays positive). Returns `NaN` if no yield in that
    /// range matches the price (non-positive or non-finite price, or no bracket found).
    #[must_use]
    pub fn yield_to_maturity(
        &self,
        target_clean_price: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> f64 {
        if !(target_clean_price.is_finite() && target_clean_price > 0.0) {
            return f64::NAN;
        }
        let m = self.periods_per_year();
        let residual = |y: f64| self.clean_price(y) - target_clean_price;

        // Price is strictly decreasing in y. Find lo (residual > 0) and hi (residual < 0).
        let mut lo = -m * (1.0 - 1e-6);
        if residual(lo) < 0.0 {
            return f64::NAN;
        }
        let mut hi = 1.0;
        while residual(hi) > 0.0 {
            hi *= 2.0;
            if hi > 1e9 {
                return f64::NAN;
            }
        }

        let mut y = if self.coupon_rate > 0.0 {
            self.coupon_rate.clamp(lo, hi)
        } else {
            0.05
        };
        for _ in 0..max_iterations.max(1) {
            let r = residual(y);
            if r.abs() < tolerance {
                return y;
            }
            if r > 0.0 {
                lo = y;
            } else {
                hi = y;
            }
            // dP/dy = -sum t * CF * DF / (1 + y/m)
            let mut slope = 0.0;
            self.for_each_cash_flow(y, |t, cf, df| slope -= t * cf * df);
            slope /= 1.0 + y / m;
            let newton = y - r / slope;
            y = if newton.is_finite() && newton > lo && newton < hi {
                newton
            } else {
                f64::midpoint(lo, hi)
            };
            if hi - lo < f64::EPSILON * (1.0 + y.abs()) {
                return y;
            }
        }
        y
    }

    /// Macaulay duration in years (cash-flow-time weighted by present value over the dirty price).
    #[must_use]
    pub fn macaulay_duration(&self, ytm: f64) -> f64 {
        let (mut weighted, mut price) = (0.0, 0.0);
        self.for_each_cash_flow(ytm, |t, cf, df| {
            weighted += t * cf * df;
            price += cf * df;
        });
        if price <= 0.0 { 0.0 } else { weighted / price }
    }

    /// Modified duration ($\operatorname{ModD} = \frac{\operatorname{MacD}}{1 + y/m} = -\frac{P'(y)}{P}$).
    #[must_use]
    pub fn modified_duration(&self, ytm: f64) -> f64 {
        self.macaulay_duration(ytm) / (1.0 + ytm / self.periods_per_year())
    }

    /// Convexity in $\text{years}^2$ ($\frac{P''(y)}{P}$ for the dirty price $P$).
    #[must_use]
    pub fn convexity(&self, ytm: f64) -> f64 {
        let m = self.periods_per_year();
        let (mut sum, mut price) = (0.0, 0.0);
        self.for_each_cash_flow(ytm, |t, cf, df| {
            sum += t * (t + 1.0 / m) * cf * df;
            price += cf * df;
        });
        if price <= 0.0 {
            return 0.0;
        }
        let base = 1.0 + ytm / m;
        sum / (price * base * base)
    }
}
