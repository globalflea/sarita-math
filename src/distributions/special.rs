// Copyright (c) 2026 the Sarita project authors
//
// special.rs
// sarita_math::distributions
//
// Pure safe-Rust IEEE-754 double-precision special functions (`erf`, `erfc`,
// `ln_gamma`, `tgamma`, `regularized_incomplete_beta`) and deterministic
// thread-safe SplitMix64 pseudo-random uniform sampling.
//
// 2026-12-25: the evaluation of the continued fraction behind `regularized_incomplete_beta` was replaced. The new
// function, `beta_fraction`, was written from the formulas of the NIST Digital Library of Mathematical Functions
// (https://dlmf.nist.gov): 8.17.22 and 8.17.23 for the fraction, 3.10(iii) for its evaluation.
//
// 2026-12-26: `ln_gamma` and `tgamma` were written again from chapter 5 of the same library: 5.4.1, 5.5.1, 5.5.3, 5.11.1.
//
// Derived from incbeta by Lewis Van Winkle (https://github.com/codeplea/incbeta),
// Copyright (C) 2016, 2017 Lewis Van Winkle, Zlib (LICENSES/incbeta.txt).
// Changed: this is an altered version, not the original software: rewritten in Rust, with another way to sum the continued fraction.

use std::f64::consts::{FRAC_2_SQRT_PI, PI, TAU};
use std::sync::atomic::{AtomicU64, Ordering};

/// Error function $\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\,dt$.
///
/// Uses the strictly positive Kummer series for $|x| \le 3$ (no subtractive cancellation)
/// and $1 - \operatorname{erfc}(|x|)$ via the Laplace continued fraction for $|x| > 3$.
#[must_use]
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let z = x.abs();
    if z <= 3.0 {
        let z2 = z * z;
        let two_z2 = 2.0 * z2;
        let mut term = 1.0;
        let mut sum = 1.0;
        for n in 1..120 {
            term *= two_z2 / ((2 * n + 1) as f64);
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        let val = FRAC_2_SQRT_PI * z * (-z2).exp() * sum;
        val.clamp(0.0, 1.0).copysign(x)
    } else {
        let c = 1.0 - erfc_positive_large(z);
        c.clamp(0.0, 1.0).copysign(x)
    }
}

/// Complementary error function $\operatorname{erfc}(x) = 1 - \operatorname{erf}(x)$.
#[must_use]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    // For |x| < 1, erfc >= 0.157 so `1 - erf` loses at most a few ulps. Beyond that the
    // continued fraction is used directly to avoid cancellation in the tail.
    if x <= -1.0 {
        2.0 - erfc_positive_large(-x)
    } else if x < 1.0 {
        1.0 - erf(x)
    } else {
        erfc_positive_large(x)
    }
}

/// Laplace continued fraction for `erfc(z)`, `z >= 1`, evaluated by backward recurrence.
/// 200 terms give full double precision on `[1, 1.5)`; 60 suffice beyond.
fn erfc_positive_large(z: f64) -> f64 {
    if z >= 27.0 {
        return 0.0;
    }
    let terms = if z < 1.5 { 200 } else { 60 };
    let mut f = 0.0;
    for m in (1..=terms).rev() {
        f = (0.5 * (m as f64)) / (z + f);
    }
    ((-z * z).exp() / PI.sqrt()) / (z + f)
}

/// `B₂, B₄, …, B₁₄` (DLMF Table 24.2.1).
const EVEN_BERNOULLI: [f64; 7] = [
    1.0 / 6.0,
    -1.0 / 30.0,
    1.0 / 42.0,
    -1.0 / 30.0,
    5.0 / 66.0,
    -691.0 / 2730.0,
    7.0 / 6.0,
];

/// From this argument on, Stirling's series is used as it stands. The first term left out of [`stirling_sum`] bounds
/// its error (DLMF 5.11(ii)): `B₁₆ / (16 · 15 · 10¹⁵)`, that is 3e-17.
const STIRLING_FROM: f64 = 10.0;

/// The sum in Stirling's series for `ln Γ(z)`, `Σ B₂ₖ / (2k (2k − 1) z^(2k−1))` for k = 1 to 7 (DLMF 5.11.1).
fn stirling_sum(z: f64) -> f64 {
    let inverse_square = (z * z).recip();
    let mut sum = 0.0;
    for (index, bernoulli) in EVEN_BERNOULLI.iter().enumerate().rev() {
        let two_k = 2.0 * (index as f64 + 1.0);
        sum = sum * inverse_square + bernoulli / (two_k * (two_k - 1.0));
    }
    sum / z
}

/// Whether `Γ` has a pole at `z`: zero and the negative whole numbers (DLMF 5.2(i)). True for `-∞` as well.
fn is_gamma_pole(z: f64) -> bool {
    z <= 0.0 && z == z.floor()
}

/// Natural logarithm of the absolute value of the Gamma function $\ln |\Gamma(z)|$.
///
/// - `z ≥ 10`: Stirling's series, DLMF 5.11.1.
/// - `|z| < 10`: the logarithm of [`tgamma`]; next to zero after one step of the recurrence, DLMF 5.5.1.
/// - `z ≤ −10`: the reflection formula, DLMF 5.5.3.
///
/// The error is a few units in the last place of the larger of 1 and the result. `NaN` at the poles (zero and the
/// negative whole numbers).
///
/// Written from these equations on 2026-12-26.
#[must_use]
pub fn ln_gamma(z: f64) -> f64 {
    if z.is_nan() || is_gamma_pole(z) {
        return f64::NAN;
    }
    if z >= STIRLING_FROM {
        // (z − ½) ln z − z + ½ ln 2π, with −z taken into the product
        return (z - 0.5) * (z.ln() - 1.0) - 0.5 + 0.5 * TAU.ln() + stirling_sum(z);
    }
    if z.abs() < 0.5 {
        return tgamma(1.0 + z).ln() - z.abs().ln();
    }
    if z > -STIRLING_FROM {
        return tgamma(z).abs().ln();
    }
    // |sin πz| depends only on the distance to the nearest whole number, which is exact.
    let sine = (PI * (z - z.round())).sin().abs();
    PI.ln() - sine.ln() - ln_gamma(1.0 - z)
}

/// Gamma function $\Gamma(z)$.
///
/// - Whole numbers up to 23: the factorial (DLMF 5.4.1), which is exact.
/// - `z ≥ 10`: `√(2π) z^(z−½) e^(−z)` times the exponential of the sum in Stirling's series, DLMF 5.11.1.
/// - Below: the argument is raised to at least 10 and the recurrence `Γ(z) = Γ(z + 1) / z` (DLMF 5.5.1) leads back.
///
/// The relative error is below 4e-15. `NaN` at the poles (zero and the negative whole numbers); `+∞` from about
/// 171.624 on, where the value does not fit in an `f64`; zero with the sign of `Γ` far below zero.
///
/// Written from these equations on 2026-12-26.
#[must_use]
pub fn tgamma(z: f64) -> f64 {
    if z.is_nan() || is_gamma_pole(z) {
        return f64::NAN;
    }
    if z > 172.0 {
        return f64::INFINITY;
    }
    if z < -190.0 {
        // Below the smallest subnormal number. Γ is negative on (−1, 0) and changes its sign at every pole.
        return if z.floor() % 2.0 == 0.0 { 0.0 } else { -0.0 };
    }
    if z <= 23.0 && z == z.floor() {
        return (1..z as u32).map(f64::from).product();
    }
    let steps = (STIRLING_FROM - z).ceil().max(0.0);
    let raised = z + steps;
    // The power in two halves: it would overflow before the result does.
    let half_power = raised.powf(0.5 * raised - 0.25);
    let mut value = half_power * (-raised).exp() * half_power * TAU.sqrt();
    value *= stirling_sum(raised).exp();
    if steps > 0.0 {
        // What the rounding of `z + steps` lost, times the derivative of ln Γ, which is nearly ln (DLMF 5.11.2).
        let lost = z - (raised - steps);
        value += value * lost * raised.ln();
        for step in (0..steps as u32).rev() {
            value /= z + f64::from(step);
        }
    }
    value
}

/// Digamma function $\psi(x) = \frac{d}{dx}\ln\Gamma(x)$.
///
/// Shifts $x$ up to $\ge 10$ with $\psi(x) = \psi(x+1) - 1/x$, then applies the asymptotic series
/// $\ln x - \frac{1}{2x} - \sum_k \frac{B_{2k}}{2k\,x^{2k}}$ through $x^{-14}$ (error $< 10^{-15}$).
/// Negative non-integers use the reflection $\psi(1-x) - \pi\cot(\pi x)$; poles return `NaN`.
#[must_use]
pub fn digamma(x: f64) -> f64 {
    if x.is_nan() || (x <= 0.0 && x == x.floor()) {
        return f64::NAN;
    }
    if x < 0.0 {
        return digamma(1.0 - x) - PI / (PI * x).tan();
    }
    let (mut z, mut acc) = (x, 0.0);
    while z < 10.0 {
        acc -= 1.0 / z;
        z += 1.0;
    }
    let inv2 = 1.0 / (z * z);
    // B2/2, B4/4, ..., B14/14 with B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66, B12=-691/2730, B14=7/6
    let series = inv2
        * (1.0 / 12.0
            - inv2
                * (1.0 / 120.0
                    - inv2
                        * (1.0 / 252.0
                            - inv2
                                * (1.0 / 240.0
                                    - inv2
                                        * (1.0 / 132.0
                                            - inv2 * (691.0 / 32760.0 - inv2 / 12.0))))));
    acc + z.ln() - 0.5 / z - series
}

/// Regularized incomplete beta function $I_x(a, b) = \frac{B(x; a, b)}{B(a, b)}$ via DLMF 8.17.22 continued fraction.
#[must_use]
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if x > (a + 1.0) / (a + b + 2.0) {
        return 1.0 - regularized_incomplete_beta(1.0 - x, b, a);
    }
    let ln_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    let front = (a * x.ln() + b * (1.0 - x).ln() - ln_beta).exp() / a;
    front * beta_fraction(x, a, b)
}

/// The continued fraction `F = 1/(1 + d₁/(1 + d₂/(1 + …)))` of DLMF 8.17.22, with the coefficients of 8.17.23:
///
/// - `d_{2m} = m (b − m) x / ((a + 2m − 1)(a + 2m))`,
/// - `d_{2m+1} = −(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1))`.
///
/// It is summed by the forward series recurrence of DLMF 3.10(iii) (3.10.13 to 3.10.15), which turns
/// `1/(1 − s₁/(1 − s₂/(1 − …)))`, here with `s_k = −d_k`, into the series `1 + t₁ + t₂ + …` where
/// `t_k = ρ_k t_{k−1}` and `ρ_k = s_k (1 + ρ_{k−1}) / (1 − s_k (1 + ρ_{k−1}))`. The partial sums are the convergents.
///
/// The caller keeps `x ≤ (a + 1)/(a + b + 2)`, where the fraction converges quickly: about 50 terms for small
/// parameters, at most about `sqrt(max(a, b))` for large ones. A result that is not a number is passed on.
fn beta_fraction(x: f64, a: f64, b: f64) -> f64 {
    let most_terms = (200.0 + 4.0 * a.max(b).sqrt()).min(1e6) as u32;
    let (mut sum, mut term, mut ratio) = (1.0, 1.0, 0.0);
    for k in 1..=most_terms {
        let m = f64::from(k / 2);
        let base = a + 2.0 * m;
        let d = if k % 2 == 0 {
            m * (b - m) * x / ((base - 1.0) * base)
        } else {
            -(a + m) * (a + b + m) * x / (base * (base + 1.0))
        };
        let step = -d * (1.0 + ratio);
        ratio = step / (1.0 - step);
        term *= ratio;
        sum += term;
        if term.is_nan() || term.abs() <= f64::EPSILON * sum.abs() {
            break;
        }
    }
    sum
}

static GLOBAL_RNG_STATE: AtomicU64 = AtomicU64::new(0x853C_49E6_748F_EA9B);

/// Generates a pseudo-random `f64` uniformly distributed in $(10^{-15}, 1.0)$ using lock-free `SplitMix64`.
#[must_use]
pub fn next_uniform_open() -> f64 {
    let mut z = GLOBAL_RNG_STATE
        .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    u.clamp(1e-15, 1.0 - f64::EPSILON)
}
