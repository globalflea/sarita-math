// Copyright (c) 2026 the Sarita project authors
//! Integration tests for continuous probability distributions and Kahan weighted sampling.

use sarita_math::distributions::special::{ln_gamma, regularized_incomplete_beta as ibeta};
use sarita_math::{
    ContinuousDistribution, DistributionError, ExponentialDistribution, NormalDistribution,
    StudentsTDistribution, UniformDistribution, WeibullDistribution, WeightedSampler,
};

#[test]
fn test_normal_distribution_pdf_cdf_and_acklam_quantile() {
    let norm = NormalDistribution::standard();

    assert!((norm.pdf(0.0) - 0.398_942_280_401_432_7).abs() < 1e-14);
    assert!((norm.cdf(0.0) - 0.5).abs() < 1e-15);
    assert!((norm.cdf(1.959_963_984_540_054) - 0.975).abs() < 1e-14);

    for x in [-3.5, -2.5, -1.0, 0.0, 1.0, 2.5, 3.5] {
        let p = norm.cdf(x);
        let recovered_x = norm.quantile(p).expect("quantile should succeed");
        assert!(
            (recovered_x - x).abs() < 1e-12,
            "Normal quantile roundtrip failed at x={x}: got {recovered_x}"
        );
    }

    assert_eq!(
        norm.quantile(0.0),
        Err(DistributionError::InvalidProbability(0.0))
    );
    assert_eq!(
        norm.quantile(1.0),
        Err(DistributionError::InvalidProbability(1.0))
    );
}

#[test]
fn test_students_t_distribution_and_ref_bug_math_002_and_008() {
    let t5 = StudentsTDistribution::new(5.0).unwrap();
    assert!((t5.variance() - (5.0 / 3.0)).abs() < 1e-12);
    assert_eq!(t5.mean(), 0.0);

    // REF-BUG-MATH-002: 1 < nu <= 2 -> variance is +infinity
    let t2 = StudentsTDistribution::new(2.0).unwrap();
    assert!(t2.variance().is_infinite());

    // REF-BUG-MATH-002: nu <= 1 -> mean and variance are NaN
    let t1 = StudentsTDistribution::new(1.0).unwrap();
    assert!(t1.variance().is_nan());
    assert!(t1.mean().is_nan());

    // REF-BUG-MATH-008: Exact Student-t CDF at nu = 1 (Cauchy: F(1) = 0.75) and nu = 2
    assert!(
        (t1.cdf(1.0) - 0.75).abs() < 1e-14,
        "Cauchy t(1) CDF(1.0) = {}, expected 0.75",
        t1.cdf(1.0)
    );
    let expected_t2_at_1 = 0.5 + 1.0 / (2.0 * 3.0_f64.sqrt());
    assert!((t2.cdf(1.0) - expected_t2_at_1).abs() < 1e-14);

    // REF-BUG-MATH-008: Quantile(CDF(x)) == x across small and moderate degrees of freedom
    for nu in [1.0, 2.0, 3.0, 5.0, 12.0] {
        let dist = StudentsTDistribution::new(nu).unwrap();
        for x in [-2.0, -0.75, 0.0, 0.75, 2.0] {
            let p = dist.cdf(x);
            let q = dist.quantile(p).unwrap();
            assert!(
                (q - x).abs() < 1e-11,
                "t({nu}) quantile(cdf({x})) = {q}, diff = {}",
                (q - x).abs()
            );
        }
    }
}

#[test]
fn test_weibull_distribution_and_ref_bug_math_001_mode_guard() {
    let w_small = WeibullDistribution::new(0.5, 2.0).unwrap();
    assert_eq!(w_small.mode(), 0.0);

    let w_exp = WeibullDistribution::new(1.0, 2.0).unwrap();
    assert_eq!(w_exp.mode(), 0.0);

    let w_rayleigh = WeibullDistribution::new(2.0, 2.0).unwrap();
    let expected_mode = 2.0 * 0.5_f64.sqrt();
    assert!((w_rayleigh.mode() - expected_mode).abs() < 1e-12);

    for p in [0.1, 0.25, 0.5, 0.75, 0.9] {
        let x = w_rayleigh.quantile(p).unwrap();
        let recovered_p = w_rayleigh.cdf(x);
        assert!((recovered_p - p).abs() < 1e-12);
    }
}

#[test]
fn test_exponential_uniform_and_ref_bug_math_004_weighted_sampler() {
    let exp_dist = ExponentialDistribution::new(2.0).unwrap();
    assert!((exp_dist.mean() - 0.5).abs() < 1e-12);
    assert!((exp_dist.variance() - 0.25).abs() < 1e-12);
    let median = 2.0_f64.ln() / 2.0;
    assert!((exp_dist.cdf(median) - 0.5).abs() < 1e-12);
    assert!((exp_dist.quantile(0.5).unwrap() - median).abs() < 1e-12);

    let u = UniformDistribution::new(2.0, 6.0).unwrap();
    assert_eq!(u.mean(), 4.0);
    assert!((u.variance() - (16.0 / 12.0)).abs() < 1e-12);
    assert_eq!(u.pdf(3.0), 0.25);
    assert_eq!(u.pdf(7.0), 0.0);
    assert_eq!(u.cdf(4.0), 0.5);
    assert_eq!(u.quantile(0.5).unwrap(), 4.0);

    // REF-BUG-MATH-004: Kahan weighted sampler upper-bound clamp
    let weights = vec![0.1; 1000];
    let sampler = WeightedSampler::new(&weights).unwrap();
    assert_eq!(sampler.sample_with_uniform(1.0), 999);
    assert_eq!(sampler.sample_with_uniform(0.0), 0);
}

fn assert_close(got: f64, want: f64, tolerance: f64, what: &str) {
    assert!(
        ((got - want) / want).abs() <= tolerance,
        "{what}: got {got:e}, want {want:e}, relative error {:e}",
        ((got - want) / want).abs()
    );
}

/// Closed forms: DLMF 8.17.5 gives `I_x(a, 1) = x^a`, `I_x(1, b) = 1 − (1 − x)^b` and, for whole parameters, a
/// binomial sum; `I_x(1/2, 1/2) = (2/π) asin √x`. Tolerance: rounding of `exp(a ln x + …)`, up to 550 here, and `ln_gamma`.
#[test]
fn test_incomplete_beta_equals_closed_forms() {
    for x in [1e-12, 0.001, 0.2, 0.4999, 0.5, 0.5001, 0.75, 0.999] {
        let arcsine = 2.0 / std::f64::consts::PI * f64::sqrt(x).asin();
        assert_close(ibeta(x, 0.5, 0.5), arcsine, 1e-14, "arcsine");
        for p in [0.25, 0.5, 1.0, 3.5, 20.0] {
            assert_close(ibeta(x, p, 1.0), x.powf(p), 1e-13, "I_x(p, 1)");
            let upper = -(p * (-x).ln_1p()).exp_m1();
            assert_close(ibeta(x, 1.0, p), upper, 1e-13, "I_x(1, p)");
        }
    }
    for (a, n) in [(1_u32, 4_u32), (2, 4), (5, 12), (12, 12), (17, 40)] {
        for x in [0.05, 0.3, 0.45, 0.8] {
            let mut choose = 1.0;
            let mut sum = 0.0;
            for j in 0..=n {
                if j >= a {
                    sum += choose * f64::powi(x, j as i32) * f64::powi(1.0 - x, (n - j) as i32);
                }
                choose *= f64::from(n - j) / f64::from(j + 1);
            }
            assert_close(
                ibeta(x, f64::from(a), f64::from(n - a + 1)),
                sum,
                5e-14,
                "sum",
            );
        }
    }
}

/// Reference values computed with mpmath (`betainc`, regularized, 40 digits). `ln_gamma` of a large parameter is a
/// large number whose rounding the exponential turns into a relative error, so the tolerance grows with `a ln a`.
#[test]
#[allow(clippy::excessive_precision)]
fn test_incomplete_beta_reference_values() {
    for (x, a, b, want, tolerance) in [
        (0.3, 0.5, 0.5, 0.369_010_119_565_545_38, 1e-14),
        (0.25, 2.0, 3.0, 0.261_718_75, 1e-14),
        (0.02, 0.05, 0.5, 0.770_587_252_563_699_86, 1e-14),
        (0.01, 0.5, 5.0, 0.242_841_890_898_437_5, 1e-14),
        (0.9, 50.0, 0.5, 0.001_204_149_832_559_811_4, 5e-14),
        (0.99, 1000.0, 0.5, 7.366_397_738_015_122e-6, 2e-12),
        (0.999, 5000.0, 0.5, 0.001_561_579_160_289_290_8, 1e-11),
        (0.35, 200.0, 300.0, 0.010_341_770_254_687_62, 2e-12),
        (0.4, 200.0, 300.0, 0.502_428_616_319_931_59, 2e-12),
        (0.999_999, 1e6, 0.5, 0.157_299_155_161_803_63, 2e-8),
    ] {
        assert_close(ibeta(x, a, b), want, tolerance, &format!("I_{x}({a}, {b})"));
    }
}

/// `I_x(a, b) + I_{1−x}(b, a) = 1` (DLMF 8.17.4) and `I_x(a, b) − I_x(a + 1, b) = x^a (1−x)^b / (a B(a, b))` (8.17.20),
/// on both sides of the point `(a + 1)/(a + b + 2)` where the evaluation changes over to `1 − x`.
#[test]
fn test_incomplete_beta_identities_at_the_change_over() {
    for (a, b) in [
        (0.5, 0.5),
        (0.5, 7.0),
        (2.5, 0.5),
        (15.0, 0.5),
        (30.0, 40.0),
    ] {
        let change = (a + 1.0) / (a + b + 2.0);
        for x in [change * (1.0 - 1e-9), change, change * (1.0 + 1e-9), 0.5] {
            assert!((ibeta(x, a, b) + ibeta(1.0 - x, b, a) - 1.0).abs() < 1e-13);
            let ln_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
            let step = (a * x.ln() + b * (1.0 - x).ln() - ln_beta).exp() / a;
            let got = ibeta(x, a, b) - ibeta(x, a + 1.0, b);
            assert!(
                (got - step).abs() < 1e-13,
                "a={a} b={b} x={x}: {got} {step}"
            );
        }
    }
    assert_eq!((ibeta(0.0, 2.0, 3.0), ibeta(1.0, 2.0, 3.0)), (0.0, 1.0));
    assert!(ibeta(f64::NAN, 2.0, 3.0).is_nan());
}
