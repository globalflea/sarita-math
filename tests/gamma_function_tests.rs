// Copyright (c) 2026 the Sarita project authors
//! The gamma function and its logarithm against the NIST Digital Library of Mathematical Functions, chapter 5, and
//! against values computed with mpmath 1.4 at 50 digits.

use std::f64::consts::PI;

use sarita_math::distributions::special::{digamma, ln_gamma, tgamma};

fn relative_error(got: f64, want: f64) -> f64 {
    ((got - want) / want).abs()
}

/// DLMF 5.4.1: `Γ(n + 1) = n!`. Up to 22! the factorial is a whole number that an `f64` holds.
#[test]
fn factorials() {
    let mut factorial = 1.0;
    for n in 1..=170_u32 {
        let z = f64::from(n);
        if n <= 23 {
            assert_eq!(tgamma(z), factorial, "Γ({n})");
        }
        // The running product collects up to n/2 units of rounding of its own.
        assert!(
            relative_error(tgamma(z), factorial) < 4e-15 + z * 1.2e-16,
            "Γ({n})"
        );
        assert!(
            (ln_gamma(z) - factorial.ln()).abs() <= 1e-15 * factorial.ln().max(1.0),
            "ln Γ({n})"
        );
        factorial *= z;
    }
    assert_eq!((ln_gamma(1.0), ln_gamma(2.0)), (0.0, 0.0));
}

/// DLMF 5.4.6 `Γ(½) = √π`, and from it by 5.5.1 every half-integer.
#[test]
fn half_integers() {
    let (mut up, mut down) = (PI.sqrt(), PI.sqrt());
    for n in 0..30 {
        let (above, below) = (f64::from(n) + 0.5, 0.5 - f64::from(n));
        assert!(relative_error(tgamma(above), up) < 5e-15, "Γ({above})");
        assert!(relative_error(tgamma(below), down) < 5e-15, "Γ({below})");
        up *= above;
        down /= below - 1.0;
    }
}

/// DLMF 5.4.6 to 5.4.8, and the minimum for positive arguments, Table 5.4.1.
#[test]
fn tabulated_values() {
    assert!(relative_error(tgamma(0.5), 1.772_453_850_905_516) < 2e-15);
    assert!(relative_error(tgamma(1.0 / 3.0), 2.678_938_534_707_747_6) < 2e-15);
    assert!(relative_error(tgamma(2.0 / 3.0), 1.354_117_939_426_400_4) < 2e-15);
    let lowest = 1.461_632_144_968_362_3;
    assert!(relative_error(tgamma(lowest), 0.885_603_194_410_888_7) < 2e-15);
    assert!(digamma(lowest).abs() < 1e-14);
}

/// `(z, Γ(z), ln |Γ(z)|)` from mpmath.
#[test]
fn reference_values() {
    #[rustfmt::skip]
    let table = [
        (10.5, 1.133_278_388_948_785_6e6, 13.940_625_219_403_764),
        (50.5, 4.290_462_912_351_959_8e63, 146.519_255_490_720_62),
        (100.5, 9.320_963_104_082_717e156, 361.435_540_467_777_6),
        (143.5, 3.220_370_481_730_808_4e246, 567.605_429_285_912_1),
        (170.5, 5.562_092_414_559_999_6e305, 704.004_427_734_204_7),
        (171.5, 9.483_367_566_824_799e307, 709.143_163_030_928_2),
        (171.62, 1.757_682_678_997_812_7e308, 709.760_204_923_997_9),
        (0.1, 9.513_507_698_668_731, 2.252_712_651_734_206),
        (1e-5, 9.999_942_279_422_556e4, 11.512_919_692_895_826),
        (3.7, 4.170_651_783_796_604, 1.428_072_326_665_388),
        (9.99, 3.548_020_170_198_311e5, 12.779_315_214_350_193),
        (10.01, 3.711_458_022_810_713_7e5, 12.824_350_262_448_247),
        (25.25, 1.382_154_913_837_397e24, 55.585_686_044_869_43),
        (150.3, 1.711_296_999_219_576_7e261, 601.511_960_833_536_4),
        (-0.1, -10.686_287_021_193_193, 2.368_961_332_728_788_6),
        (-3.7, 0.251_643_995_902_422_7, -1.379_739_904_965_824_5),
        (-9.999, 2.762_224_760_915_568_3e-4, -8.194_303_944_153_827),
        (-20.3, -6.435_466_204_989_327e-19, -41.887_292_480_135_24),
        (-100.5, -3.353_690_819_807_678_6e-159, -364.900_968_309_427_35),
        (-170.3, -1.144_927_998_387_812_2e-307, -706.758_281_797_647_2),
    ];
    for (z, gamma, logarithm) in table {
        assert!(
            relative_error(tgamma(z), gamma) < 4e-15,
            "Γ({z}) = {:e}",
            tgamma(z)
        );
        let scale = f64::max(1.0, f64::abs(logarithm));
        assert!(
            (ln_gamma(z) - logarithm).abs() < 2e-15 * scale,
            "ln Γ({z}) = {}",
            ln_gamma(z)
        );
    }
    for (z, logarithm) in [
        (1e3, 5.905_220_423_209_181e3),
        (12_345.678, 1.039_599_199_055_460_6e5),
        (1e6, 1.281_550_456_914_761_2e7),
        (1e10, 2.202_585_092_888_105_8e11),
        (1e100, 2.292_585_092_994_045_7e102),
        (1e300, 6.897_755_278_982_137e302),
        (-1000.5, -5.914_437_701_116_852e3),
    ] {
        assert!(
            relative_error(ln_gamma(z), logarithm) < 1e-15,
            "ln Γ({z}) = {}",
            ln_gamma(z)
        );
    }
}

/// DLMF 5.5.1, 5.5.3 and 5.5.5 (with n = 2), across the places where the evaluation changes.
#[test]
fn recurrence_reflection_and_duplication() {
    for i in 1..1600 {
        let z = f64::from(i) * 103.0 / 1024.0; // so that z + 1, z + ½, 2z and 1 − z are exact
        assert!(
            relative_error(tgamma(z + 1.0), z * tgamma(z)) < 1e-14,
            "recurrence at {z}"
        );
        assert!(
            (ln_gamma(z + 1.0) - ln_gamma(z) - z.ln()).abs()
                < 2e-15 * ln_gamma(z + 1.0).abs().max(1.0)
        );
        if z < 80.0 {
            let doubled = 2.0_f64.powf(2.0 * z - 1.0) / PI.sqrt() * tgamma(z) * tgamma(z + 0.5);
            assert!(
                relative_error(tgamma(2.0 * z), doubled) < 2e-14,
                "duplication at {z}"
            );
        }
        if z < 100.0 && z != z.floor() {
            let sine =
                (PI * (z - z.round())).sin() * if z.round() % 2.0 == 0.0 { 1.0 } else { -1.0 };
            assert!(
                (tgamma(z) * tgamma(1.0 - z) * sine / PI - 1.0).abs() < 2e-14,
                "reflection at {z}"
            );
        }
    }
}

#[test]
fn poles_limits_and_signs() {
    for pole in [
        0.0,
        -0.0,
        -1.0,
        -2.0,
        -170.0,
        -1e15,
        -1e300,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        assert!(tgamma(pole).is_nan() && ln_gamma(pole).is_nan(), "{pole}");
    }
    assert_eq!(
        (tgamma(f64::INFINITY), ln_gamma(f64::INFINITY)),
        (f64::INFINITY, f64::INFINITY)
    );
    assert!(tgamma(171.624).is_finite());
    assert_eq!(
        (tgamma(171.63), tgamma(1e6)),
        (f64::INFINITY, f64::INFINITY)
    );
    // Close to a pole Γ(z) is 1/z, −1/(z + 1), …
    assert!(
        relative_error(tgamma(1e-300), 1e300) < 1e-15
            && relative_error(tgamma(-1e-300), -1e300) < 1e-15
    );
    assert!(relative_error(ln_gamma(1e-310), -f64::ln(1e-310)) < 1e-15);
    // Negative on (−1, 0), then changing sign at every pole; also where the value is too small for an `f64`.
    for n in 0..400 {
        let z = -0.5 - f64::from(n);
        assert_eq!(tgamma(z).is_sign_negative(), n % 2 == 0, "Γ({z})");
    }
}
