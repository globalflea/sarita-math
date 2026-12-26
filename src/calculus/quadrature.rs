// Copyright (c) 2026 the Sarita project authors
//
// quadrature.rs
// sarita_math::calculus
//
// Adaptive 7/15-point Gauss-Kronrod numerical quadrature with recursion depth
// and relative interval-collapse guards (`REF-BUG-MATH-007`) plus node-reuse
// optimization (`REF-BUG-MATH-011`).

use super::CalculusError;

/// Adaptive 7/15-point Gauss–Kronrod numerical quadrature for univariate functions.
///
/// Implements proactive resolutions for:
/// - `REF-BUG-MATH-007`: prevents infinite recursion on endpoints with asymptotic behavior.
/// - `REF-BUG-MATH-011`: reuses the 7 Gauss function evaluations at the matching even-indexed
///   Kronrod abscissae (reducing evaluations per subinterval from 21 to 15) and scales the
///   minimum interval width check by coordinate magnitude.
#[derive(Debug, Clone, Copy)]
pub struct GaussKronrodQuadrature;

impl GaussKronrodQuadrature {
    /// Gauss 7-point weights (corresponding to `X_K[0]`, `X_K[2]`, `X_K[4]`, `X_K[6]`).
    const W_G: [f64; 4] = [
        0.417_959_183_673_469_4,
        0.381_830_050_505_118_9,
        0.279_705_391_489_276_7,
        0.129_484_966_168_869_7,
    ];

    /// Kronrod 15-point abscissae (non-negative half). Even indices `0, 2, 4, 6` are the Gauss 7-point nodes.
    const X_K: [f64; 8] = [
        0.0,
        0.207_784_955_007_898_5,
        0.405_845_151_377_397_2,
        0.586_087_235_467_691_1,
        0.741_531_185_599_394_4,
        0.864_864_423_359_769_1,
        0.949_107_912_342_758_5,
        0.991_455_371_120_812_6,
    ];

    /// Kronrod 15-point weights.
    const W_K: [f64; 8] = [
        0.209_482_141_084_727_8,
        0.204_432_940_075_298_9,
        0.190_350_578_064_785_4,
        0.169_004_726_639_268,
        0.140_653_259_715_525_9,
        0.104_790_010_322_250_2,
        0.063_092_092_629_978_6,
        0.022_935_322_010_529_2,
    ];

    /// Integrates function $f(x)$ over $[a, b]$ with adaptive relative and absolute error tolerances.
    ///
    /// # Errors
    /// Returns [`CalculusError`] if bounds are `NaN`, a subinterval collapses (`SingularityDetected`),
    /// or `max_depth` is exceeded (`MaxRecursionDepthExceeded`).
    pub fn integrate<F>(
        f: F,
        a: f64,
        b: f64,
        relative_tolerance: f64,
        absolute_tolerance: f64,
        max_depth: usize,
    ) -> Result<(f64, f64), CalculusError>
    where
        F: Fn(f64) -> f64,
    {
        if a.is_nan() || b.is_nan() {
            return Err(CalculusError::StepSizeUnderflow);
        }
        if (a - b).abs() == 0.0 {
            return Ok((0.0, 0.0));
        }
        Self::adaptive_integrate(
            &f,
            a,
            b,
            relative_tolerance,
            absolute_tolerance,
            0,
            max_depth,
        )
    }

    fn adaptive_integrate<F>(
        f: &F,
        a: f64,
        b: f64,
        rel_tol: f64,
        abs_tol: f64,
        depth: usize,
        max_depth: usize,
    ) -> Result<(f64, f64), CalculusError>
    where
        F: Fn(f64) -> f64,
    {
        // REF-BUG-MATH-007: Guard against stack overflow or interval collapse
        if depth >= max_depth {
            return Err(CalculusError::MaxRecursionDepthExceeded { depth });
        }
        let h = b - a;
        let scale = a.abs().max(b.abs()).max(1.0);
        if h.abs() <= 100.0 * f64::EPSILON * scale {
            return Err(CalculusError::SingularityDetected {
                interval: format!("[{a}, {b}]"),
            });
        }

        let center = f64::midpoint(a, b);
        let half_length = 0.5 * h;

        let f0 = f(center);
        let mut i_g = f0 * Self::W_G[0];
        let mut i_k = f0 * Self::W_K[0];

        // REF-BUG-MATH-011: Evaluate the 7 symmetric Kronrod pairs once and reuse even nodes for Gauss-7
        for j in 1..8 {
            let ab = half_length * Self::X_K[j];
            let f_pair = f(center - ab) + f(center + ab);
            i_k += Self::W_K[j] * f_pair;
            if j % 2 == 0 {
                i_g += Self::W_G[j / 2] * f_pair;
            }
        }

        let val_g = i_g * half_length;
        let val_k = i_k * half_length;
        let err = (val_k - val_g).abs();

        let tolerance = abs_tol.max(rel_tol * val_k.abs());
        if err <= tolerance {
            return Ok((val_k, err));
        }

        let (val1, err1) =
            Self::adaptive_integrate(f, a, center, rel_tol, abs_tol * 0.5, depth + 1, max_depth)?;
        let (val2, err2) =
            Self::adaptive_integrate(f, center, b, rel_tol, abs_tol * 0.5, depth + 1, max_depth)?;

        Ok((val1 + val2, err1 + err2))
    }
}
