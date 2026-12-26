// Copyright (c) 2026 the Sarita project authors
//! Integration tests for `entropy` / `log_pdf`, `digamma`, the high-precision tails of the
//! normal and Student-t distributions, and the 5-point finite-difference derivative.
//! Reference values computed with mpmath at 30 significant digits.

use sarita_math::distributions::special::{digamma, erfc};
use sarita_math::{
    ContinuousDistribution, ExponentialDistribution, FiniteDifference, GaussKronrodQuadrature,
    NormalDistribution, StudentsTDistribution, UniformDistribution, WeibullDistribution,
};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn test_digamma_matches_reference() {
    let cases = [
        (0.1, -10.423_754_940_411_076),
        (0.5, -1.963_510_026_021_423_5),
        (1.0, -0.577_215_664_901_532_9),
        (2.5, 0.703_156_640_645_243_2),
        (7.3, 1.917_820_335_637_986),
        (12.0, 2.442_661_679_975_812),
        (100.0, 4.600_161_852_738_087),
        (-0.5, 0.036_489_973_978_576_52),
        (-2.7, -1.115_347_129_140_689_6),
    ];
    for (x, expect) in cases {
        assert!(rel(digamma(x), expect) < 1e-13, "psi({x}) = {}", digamma(x));
    }
    assert!(digamma(0.0).is_nan() && digamma(-3.0).is_nan());
}

#[test]
fn test_closed_form_entropies() {
    let n = NormalDistribution::new(1.0, 2.0).expect("valid");
    assert!(
        rel(
            n.entropy(),
            0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E * 4.0).ln()
        ) < 1e-15
    );
    assert!(
        rel(
            ExponentialDistribution::new(2.0).expect("valid").entropy(),
            1.0 - 2.0_f64.ln()
        ) < 1e-15
    );
    assert!(
        rel(
            UniformDistribution::new(-1.0, 3.0)
                .expect("valid")
                .entropy(),
            4.0_f64.ln()
        ) < 1e-15
    );
    // Weibull(k = 1) is Exponential(1/λ): entropy 1 + ln λ.
    let w = WeibullDistribution::new(1.0, 2.5).expect("valid");
    assert!(rel(w.entropy(), 1.0 + 2.5_f64.ln()) < 1e-15);
    for (nu, expect) in [
        (0.7, 3.020_443_812_089_16),
        (1.0, 2.531_024_246_969_290_8),
        (3.0, 1.773_477_571_863_291),
        (30.0, 1.452_543_329_787_207_5),
    ] {
        let t = StudentsTDistribution::new(nu).expect("valid");
        assert!(
            rel(t.entropy(), expect) < 1e-13,
            "t({nu}) entropy {}",
            t.entropy()
        );
    }
}

#[test]
fn test_entropy_equals_minus_integral_of_f_ln_f() {
    let check = |d: &dyn ContinuousDistribution, a: f64, b: f64| {
        let (h, _) = GaussKronrodQuadrature::integrate(
            |x| {
                let lp = d.log_pdf(x);
                if lp.is_finite() { -lp.exp() * lp } else { 0.0 }
            },
            a,
            b,
            1e-12,
            1e-13,
            60,
        )
        .expect("smooth integrand");
        assert!(
            (h - d.entropy()).abs() < 1e-9,
            "numeric {h} vs closed form {}",
            d.entropy()
        );
    };
    check(
        &NormalDistribution::new(0.3, 1.7).expect("valid"),
        -20.0,
        20.0,
    );
    check(
        &WeibullDistribution::new(2.5, 1.3).expect("valid"),
        0.0,
        12.0,
    );
    check(
        &ExponentialDistribution::new(0.8).expect("valid"),
        0.0,
        80.0,
    );
    check(
        &StudentsTDistribution::new(5.0).expect("valid"),
        -2000.0,
        2000.0,
    );
}

#[test]
fn test_log_pdf_consistent_and_finite_in_underflow_region() {
    let n = NormalDistribution::STANDARD;
    let t = StudentsTDistribution::new(4.0).expect("valid");
    let w = WeibullDistribution::new(1.7, 2.0).expect("valid");
    for x in [-3.0, -0.5, 0.0, 0.7, 2.2, 5.0] {
        assert!((n.log_pdf(x) - n.pdf(x).ln()).abs() < 1e-13);
        assert!((t.log_pdf(x) - t.pdf(x).ln()).abs() < 1e-13);
        if x > 0.0 {
            assert!((w.log_pdf(x) - w.pdf(x).ln()).abs() < 1e-13);
        }
    }
    // pdf underflows to 0 here, log_pdf stays exact: -0.5*40² - ln√(2π).
    assert_eq!(n.pdf(40.0), 0.0);
    assert!(
        rel(
            n.log_pdf(40.0),
            -800.0 - 0.5 * (2.0 * std::f64::consts::PI).ln()
        ) < 1e-15
    );
    assert_eq!(
        ExponentialDistribution::new(1.0)
            .expect("valid")
            .log_pdf(-1.0),
        f64::NEG_INFINITY
    );
    assert_eq!(
        UniformDistribution::STANDARD.log_pdf(2.0),
        f64::NEG_INFINITY
    );
}

#[test]
fn test_normal_and_students_t_tails_regression() {
    // Normal lower tail no longer cancels to 0 (REF: mpmath ncdf).
    let n = NormalDistribution::STANDARD;
    assert!(rel(n.cdf(-10.0), 7.619_853_024_160_526e-24) < 1e-13);
    assert!(rel(n.cdf(-6.0), 9.865_876_450_376_98e-10) < 1e-13);
    assert!(rel(1.0 - n.cdf(6.0), 9.865_876_450_376_98e-10) < 1e-6); // upper tail limited by 1-x
    assert!(rel(n.quantile(1e-15).expect("ok"), -7.941_345_326_170_997) < 1e-14);
    // `1.0 - 1e-10` rounds to 0.99999999989999999173 in binary64; its exact quantile (mpmath):
    assert!(rel(n.quantile(1.0 - 1e-10).expect("ok"), 6.361_340_889_697_422) < 1e-13);
    assert!(rel(erfc(2.9), 4.109_787_809_945_886e-5) < 1e-14);

    // Student-t quantile is an inverse of the CDF in relative terms, including ν < 1 and tiny p.
    for nu in [0.5, 1.0, 1.5, 2.0, 3.0, 30.0] {
        let t = StudentsTDistribution::new(nu).expect("valid");
        for p in [1e-12, 1e-6, 0.01, 0.3, 0.7, 0.999] {
            let q = t.quantile(p).expect("ok");
            let back = if p < 0.5 { t.cdf(q) } else { 1.0 - t.cdf(-q) };
            assert!(rel(back, p) < 1e-11, "nu={nu} p={p}: cdf(q)={back}");
        }
    }
}

#[test]
fn test_five_point_derivative_beats_two_point() {
    let f = |x: f64| x.sin() * x.exp();
    let exact = |x: f64| x.exp() * (x.sin() + x.cos());
    for x in [-2.0, 0.3, 1.0, 4.5, 20.0] {
        let five = FiniteDifference::derivative_five_point(f, x);
        let two = FiniteDifference::derivative(f, x);
        // At x = 20 the step scales with |x| (h ≈ 0.015) while e^x varies on a unit scale, so the
        // O(h^4) truncation term dominates (≈6e-9) and the 2-point formula is more accurate there.
        let tol = if x.abs() > 10.0 { 1e-8 } else { 1e-10 };
        assert!(
            rel(five, exact(x)) < tol,
            "x={x}: five-point rel err {}",
            rel(five, exact(x))
        );
        if x.abs() <= 5.0 {
            assert!(rel(five, exact(x)) <= rel(two, exact(x)), "x={x}");
        }
    }
    // Exact for polynomials up to degree 4.
    let quartic = |x: f64| 3.0 * x.powi(4) - x.powi(3) + 2.0 * x - 7.0;
    assert!(
        rel(
            FiniteDifference::derivative_five_point(quartic, 1.5),
            12.0 * 3.375 - 3.0 * 2.25 + 2.0
        ) < 1e-10
    );
}
