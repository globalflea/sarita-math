// Copyright (c) 2026 the Sarita project authors
//! Integration tests for Black-Scholes, Greeks, Implied Volatility, DayCounter, MarketCalendar, YieldCurve, and FixedRateBond.

use sarita_math::{
    BlackScholes, BusinessDayConvention, CalendarDate, ContinuousDistribution, DayCounter,
    DayCounterConvention, FixedRateBond, ImpliedVolatility, MarketCalendar, MarketCalendarType,
    NormalDistribution, OptionType, Vector, YieldCurve,
};

#[test]
fn test_hull_standard_option_pricing_and_put_call_parity() {
    let (s, k, t, r, q, v) = (100.0, 100.0, 1.0, 0.05, 0.0, 0.20);

    let call = BlackScholes::price(OptionType::Call, s, k, t, r, q, v);
    let put = BlackScholes::price(OptionType::Put, s, k, t, r, q, v);

    assert!((call - 10.4506).abs() < 1e-4);
    assert!((put - 5.5735).abs() < 1e-4);

    let parity_lhs = call - put;
    let parity_rhs = s * (-q * t).exp() - k * (-r * t).exp();
    assert!((parity_lhs - parity_rhs).abs() < 1e-12);
}

#[test]
fn test_greeks_vs_finite_differences_and_black76() {
    let (s, k, t, r, q, v) = (105.0, 100.0, 0.75, 0.04, 0.015, 0.25);
    let greeks = BlackScholes::greeks(OptionType::Call, s, k, t, r, q, v);

    let h_s = 1e-4;
    let p_s_plus = BlackScholes::price(OptionType::Call, s + h_s, k, t, r, q, v);
    let p_s_minus = BlackScholes::price(OptionType::Call, s - h_s, k, t, r, q, v);
    let p_s_center = BlackScholes::price(OptionType::Call, s, k, t, r, q, v);
    let fd_delta = (p_s_plus - p_s_minus) / (2.0 * h_s);
    let fd_gamma = (p_s_plus - 2.0 * p_s_center + p_s_minus) / (h_s * h_s);
    assert!((greeks.delta - fd_delta).abs() < 1e-6);
    assert!((greeks.gamma - fd_gamma).abs() < 1e-5);

    let h_v = 1e-4;
    let p_v_plus = BlackScholes::price(OptionType::Call, s, k, t, r, q, v + h_v);
    let p_v_minus = BlackScholes::price(OptionType::Call, s, k, t, r, q, v - h_v);
    let fd_vega = ((p_v_plus - p_v_minus) / (2.0 * h_v)) / 100.0;
    assert!((greeks.vega - fd_vega).abs() < 1e-6);

    let h_t = 1e-5;
    let p_t_plus = BlackScholes::price(OptionType::Call, s, k, t + h_t, r, q, v);
    let p_t_minus = BlackScholes::price(OptionType::Call, s, k, t - h_t, r, q, v);
    let fd_theta = -((p_t_plus - p_t_minus) / (2.0 * h_t)) / 365.0;
    assert!((greeks.theta - fd_theta).abs() < 1e-5);

    let call76 = BlackScholes::price_black76(OptionType::Call, 1500.0, 1500.0, 0.5, 0.05, 0.30);
    let put76 = BlackScholes::price_black76(OptionType::Put, 1500.0, 1500.0, 0.5, 0.05, 0.30);
    assert!((call76 - put76).abs() < 1e-10);
}

#[test]
fn test_day_counter_and_market_calendar_conventions() {
    let d1 = CalendarDate::ymd(2024, 1, 1);
    let d2 = CalendarDate::ymd(2024, 7, 1);
    let act360 = DayCounter::new(DayCounterConvention::Actual360);
    let act365 = DayCounter::new(DayCounterConvention::Actual365Fixed);
    assert_eq!(act360.day_count(d1, d2), 182);
    assert!((act360.year_fraction(d1, d2) - (182.0 / 360.0)).abs() < 1e-12);
    assert!((act365.year_fraction(d1, d2) - (182.0 / 365.0)).abs() < 1e-12);

    let feb28 = CalendarDate::ymd(2023, 2, 28);
    let aug31 = CalendarDate::ymd(2023, 8, 31);
    assert_eq!(
        DayCounter::new(DayCounterConvention::Thirty360US).day_count(feb28, aug31),
        183
    );
    assert_eq!(
        DayCounter::new(DayCounterConvention::Thirty360European).day_count(feb28, aug31),
        182
    );

    let isda = DayCounter::new(DayCounterConvention::ActualActualISDA)
        .year_fraction(CalendarDate::ymd(2023, 7, 1), CalendarDate::ymd(2024, 7, 1));
    assert!((isda - ((184.0 / 365.0) + (182.0 / 366.0))).abs() < 1e-10);

    let nyse = MarketCalendar::new(MarketCalendarType::Nyse);
    assert!(nyse.is_weekend(CalendarDate::ymd(2026, 9, 26)));
    assert!(nyse.is_weekend(CalendarDate::ymd(2026, 9, 27)));
    assert!(nyse.is_business_day(CalendarDate::ymd(2026, 9, 28)));
    assert!(nyse.is_holiday(CalendarDate::ymd(2026, 7, 3)));
    assert!(nyse.is_holiday(CalendarDate::ymd(2026, 11, 26)));
    assert_eq!(
        nyse.adjust(
            CalendarDate::ymd(2026, 7, 4),
            BusinessDayConvention::Following
        ),
        CalendarDate::ymd(2026, 7, 6)
    );
}

#[test]
fn test_implied_volatility_yield_curve_bond_and_umbrella() {
    let (s, k, t, r, q, true_vol) = (190.0, 195.0, 45.0 / 365.0, 0.0525, 0.012, 0.285);
    let call_p = BlackScholes::price(OptionType::Call, s, k, t, r, q, true_vol);
    let iv_call = ImpliedVolatility::solve(OptionType::Call, call_p, s, k, t, r, q, 50, 1e-7)
        .expect("call IV should converge");
    assert!((iv_call - true_vol).abs() < 1e-6);

    let put_p = BlackScholes::price(OptionType::Put, s, k, t, r, q, true_vol);
    let iv_put = ImpliedVolatility::solve(OptionType::Put, put_p, s, k, t, r, q, 50, 1e-7)
        .expect("put IV should converge");
    assert!((iv_put - true_vol).abs() < 1e-6);

    assert!(
        ImpliedVolatility::solve(
            OptionType::Call,
            150.0,
            100.0,
            100.0,
            1.0,
            0.05,
            0.0,
            50,
            1e-7
        )
        .is_none()
    );

    let maturities = vec![0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0];
    let zero_rates = vec![0.045, 0.046, 0.048, 0.050, 0.053, 0.056, 0.058];
    let curve = YieldCurve::new(maturities.clone(), zero_rates.clone()).unwrap();
    for (ti, ri) in maturities.iter().zip(zero_rates.iter()) {
        assert!((curve.zero_rate(*ti) - ri).abs() < 1e-10);
    }
    let df3 = curve.discount_factor(3.0);
    assert!(df3 > 0.8 && df3 < 0.9);
    let fwd = curve.forward_rate(1.0, 2.0);
    assert!(fwd > 0.045 && fwd < 0.060);

    let bond = FixedRateBond::new(100.0, 0.05, 2, 5.0);
    assert!((bond.clean_price(0.05) - 100.0).abs() < 1e-10);
    let disc_p = bond.clean_price(0.06);
    assert!((bond.yield_to_maturity(disc_p, 1e-8, 50) - 0.06).abs() < 1e-7);
    assert!(bond.modified_duration(0.05) < bond.macaulay_duration(0.05));
    assert!(bond.convexity(0.05) > 0.0);

    assert_eq!(Vector::new(vec![3.0, 4.0]).norm(), 5.0);
    assert_eq!(NormalDistribution::standard().cdf(0.0), 0.5);
}

#[test]
fn test_nyse_observance_rules_and_act_act_antisymmetry() {
    let nyse = MarketCalendar::new(MarketCalendarType::Nyse);
    // Saturday New Year's Day is not observed on the preceding Friday (NYSE Rule 7.2).
    assert!(nyse.is_business_day(CalendarDate::ymd(2021, 12, 31)));
    assert!(nyse.is_business_day(CalendarDate::ymd(2027, 12, 31)));
    // Sunday New Year's Day is observed on Monday.
    assert!(!nyse.is_business_day(CalendarDate::ymd(2023, 1, 2)));
    // Juneteenth: first observed 2022 (Monday 20th, as the 19th was a Sunday); open in 2021.
    assert!(nyse.is_business_day(CalendarDate::ymd(2021, 6, 18)));
    assert!(!nyse.is_business_day(CalendarDate::ymd(2022, 6, 20)));
    assert!(!nyse.is_business_day(CalendarDate::ymd(2026, 6, 19)));
    // Easter for any year is a valid date and never panics (proleptic, Euclidean arithmetic).
    assert_eq!(
        MarketCalendar::easter_sunday(2024),
        CalendarDate::ymd(2024, 3, 31)
    );
    for year in [-400, -1, 0, 1, 1583, 9999] {
        let e = MarketCalendar::easter_sunday(year);
        assert!(
            CalendarDate::new(e.year, e.month, e.day).is_some(),
            "year {year}"
        );
        let _ = nyse.is_business_day(e);
    }

    let dc = DayCounter::new(DayCounterConvention::ActualActualISDA);
    let (a, b) = (
        CalendarDate::ymd(2023, 6, 1),
        CalendarDate::ymd(2025, 3, 15),
    );
    assert!((dc.year_fraction(a, b) + dc.year_fraction(b, a)).abs() < 1e-15);
    assert!(dc.year_fraction(b, a) < 0.0);
}

#[test]
fn test_bond_stub_schedule_consistency_and_bracketed_ytm() {
    // Whole-period maturity: clean == dirty, accrued == 0 (unchanged behaviour).
    let whole = FixedRateBond::new(100.0, 0.05, 2, 2.0);
    assert_eq!(whole.accrued_interest(), 0.0);
    assert!((whole.clean_price(0.05) - 100.0).abs() < 1e-12);

    // 2.3 years semi-annual: first coupon in 0.3y, so 0.4 of a period has accrued.
    let stub = FixedRateBond::new(100.0, 0.05, 2, 2.3);
    assert!((stub.accrued_interest() - 1.0).abs() < 1e-12);
    let y = 0.06;
    let h = 1e-6;
    let dirty = stub.dirty_price(y);
    assert!((stub.clean_price(y) - (dirty - 1.0)).abs() < 1e-12);
    let slope = (stub.dirty_price(y + h) - stub.dirty_price(y - h)) / (2.0 * h);
    let curv = (stub.dirty_price(y + h) - 2.0 * dirty + stub.dirty_price(y - h)) / (h * h);
    assert!(
        (stub.modified_duration(y) + slope / dirty).abs() < 1e-7,
        "duration = -P'/P"
    );
    assert!(
        (stub.convexity(y) - curv / dirty).abs() < 1e-3,
        "convexity = P''/P"
    );

    // Bracketed YTM round-trips across a wide range, including distressed prices.
    let b30 = FixedRateBond::new(100.0, 0.05, 2, 30.0);
    for price in [5.0, 15.0, 60.0, 100.0, 140.0] {
        let ytm = b30.yield_to_maturity(price, 1e-10, 200);
        assert!(
            (b30.clean_price(ytm) - price).abs() < 1e-8,
            "price {price} -> ytm {ytm}"
        );
    }
    assert!(b30.yield_to_maturity(-1.0, 1e-10, 50).is_nan());
}
