// Copyright (c) 2026 the Sarita project authors
//! Integration tests for Akima and monotonic Cubic Hermite (PCHIP) splines.

use sarita_math::{AkimaSpline, CubicHermiteSpline, InterpolationError};

#[test]
fn test_akima_spline_knot_points() {
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let y = vec![0.0, 0.8415, 0.9093, 0.1411, -0.7568, -0.9589];

    let spline = AkimaSpline::new(x.clone(), y.clone()).expect("Akima spline should succeed");

    for (xi, yi) in x.iter().zip(y.iter()) {
        let val = spline
            .evaluate(*xi)
            .expect("knot evaluation should succeed");
        assert!((val - yi).abs() < 1e-10);
    }

    let mid = spline
        .evaluate(1.5)
        .expect("midpoint evaluation should succeed");
    assert!((mid - 1.5_f64.sin()).abs() < 0.05);
}

#[test]
fn test_akima_spline_ref_bug_math_005_collinear_slope_guard() {
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let y = vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0];

    let spline = AkimaSpline::new(x, y).expect("collinear Akima spline should succeed");

    for query_x in [1.5, 2.5, 3.5, 4.5, 5.5] {
        let val = spline.evaluate(query_x).unwrap();
        assert!(!val.is_nan());
        assert!((val - 2.0 * query_x).abs() < 1e-10);
    }
}

#[test]
fn test_cubic_hermite_spline_monotonicity_preservation() {
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let y = vec![0.0, 0.0, 1.0, 1.0, 2.0];

    let spline =
        CubicHermiteSpline::new(x.clone(), y.clone()).expect("PCHIP spline should succeed");

    for (xi, yi) in x.iter().zip(y.iter()) {
        let val = spline.evaluate(*xi).unwrap();
        assert!((val - yi).abs() < 1e-10);
    }

    assert!((spline.evaluate(0.5).unwrap() - 0.0).abs() < 1e-10);
    assert!((spline.evaluate(2.5).unwrap() - 1.0).abs() < 1e-10);
    assert!(matches!(
        spline.evaluate(5.0),
        Err(InterpolationError::OutOfBounds { .. })
    ));
}
