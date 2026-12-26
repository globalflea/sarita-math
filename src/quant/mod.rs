// Copyright (c) 2026 the Sarita project authors
//
// mod.rs
// sarita_math::quant
//
// Quantitative finance primitives: Black-Scholes-Merton pricing & first/second-order
// Greeks, implied volatility root-finding, day-count conventions, NYSE/TARGET exchange
// calendars, interpolated zero-coupon yield curves, and fixed-rate bond analytics.

/// Black–Scholes–Merton (1973) and Black-76 analytical option pricing and Greeks.
pub mod black_scholes;
/// Fixed-rate coupon bond pricing, yield-to-maturity, duration, and convexity.
pub mod bond_analytics;
/// Proleptic Gregorian calendar date and ISDA/bond day-count fraction conventions.
pub mod day_counter;
/// Brenner–Subrahmanyam + Newton–Raphson / bisection implied volatility solver.
pub mod implied_volatility;
/// NYSE, TARGET, and weekend business day calendars and date-rolling conventions.
pub mod market_calendar;
/// Continuous and Akima-interpolated zero-coupon yield curves.
pub mod yield_curve;

pub use black_scholes::{BlackScholes, OptionGreeks, OptionType};
pub use bond_analytics::FixedRateBond;
pub use day_counter::{CalendarDate, DayCounter, DayCounterConvention};
pub use implied_volatility::ImpliedVolatility;
pub use market_calendar::{BusinessDayConvention, MarketCalendar, MarketCalendarType};
pub use yield_curve::YieldCurve;

/// Umbrella namespace and version metadata for quantitative finance analytics.
#[derive(Debug, Clone, Copy)]
pub struct SaritaMathQuant;

impl SaritaMathQuant {
    /// Semantic version of the `quant` subsystem.
    pub const VERSION: &'static str = "1.0.0";
}
