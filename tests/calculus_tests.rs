// Copyright (c) 2026 the Sarita project authors
//! Integration tests for automatic differentiation, finite differences, and Gauss-Kronrod quadrature.

use std::cell::Cell;
use std::f64::consts::PI;

use sarita_math::{CalculusError, DualNumber, FiniteDifference, GaussKronrodQuadrature, Vector};

#[test]
fn test_dual_number_forward_mode_autodiff() {
    // f(x) = x^3 + 2x + sin(x) at x = 2.0 -> f'(2) = 14 + cos(2)
    let x = DualNumber::variable(2.0);
    let fx = x.pow(3.0) + x * 2.0 + x.sin();
    let expected = 14.0 + 2.0_f64.cos();
    assert!((fx.dual - expected).abs() < 1e-12);

    // Chain rule: exp(sqrt(x)) at x = 4.0 -> f'(4) = exp(2) / 4
    let x4 = DualNumber::variable(4.0);
    let f_chain = x4.sqrt().exp();
    let expected_chain = 2.0_f64.exp() * 0.25;
    assert!((f_chain.dual - expected_chain).abs() < 1e-12);
}

#[test]
fn test_finite_difference_derivative_gradient_hessian_jacobian() {
    let d = FiniteDifference::derivative(|x| x * x, 3.0);
    assert!((d - 6.0).abs() < 1e-7);

    let pt = Vector::new(vec![1.0, 2.0]);
    let grad = FiniteDifference::gradient(|v| v[0] * v[0] + 2.0 * v[1] * v[1], &pt);
    assert!((grad[0] - 2.0).abs() < 1e-7);
    assert!((grad[1] - 8.0).abs() < 1e-7);

    let h = FiniteDifference::hessian(|v| v[0] * v[0] + 2.0 * v[1] * v[1], &pt);
    assert!((h[(0, 0)] - 2.0).abs() < 1e-5);
    assert!((h[(0, 1)] - 0.0).abs() < 1e-5);
    assert!((h[(1, 0)] - 0.0).abs() < 1e-5);
    assert!((h[(1, 1)] - 4.0).abs() < 1e-5);

    let jac =
        FiniteDifference::jacobian(|v| Vector::new(vec![v[0] * v[1], v[0] + v[1] * v[1]]), &pt);
    assert!((jac[(0, 0)] - 2.0).abs() < 1e-7);
    assert!((jac[(0, 1)] - 1.0).abs() < 1e-7);
    assert!((jac[(1, 0)] - 1.0).abs() < 1e-7);
    assert!((jac[(1, 1)] - 4.0).abs() < 1e-7);
}

#[test]
fn test_gauss_kronrod_quadrature_and_ref_bug_math_007_and_011() {
    let eval_count = Cell::new(0usize);
    let (val, err) = GaussKronrodQuadrature::integrate(
        |x| {
            eval_count.set(eval_count.get() + 1);
            x.sin()
        },
        0.0,
        PI,
        1e-8,
        1e-10,
        50,
    )
    .expect("quadrature should succeed");

    assert!((val - 2.0).abs() < 1e-12);
    assert!(err < 1e-11);
    // REF-BUG-MATH-011: A single G7/K15 panel must evaluate f exactly 15 times (not 21)
    assert_eq!(eval_count.get(), 15);

    let (norm_area, _) = GaussKronrodQuadrature::integrate(
        |x| (1.0 / (2.0 * PI).sqrt()) * (-0.5 * x * x).exp(),
        -1.959_963_984_54,
        1.959_963_984_54,
        1e-8,
        1e-10,
        50,
    )
    .expect("normal integral should succeed");
    assert!((norm_area - 0.95).abs() < 1e-6);

    // REF-BUG-MATH-007: Singularity at endpoint 0 exceeds max recursion depth cleanly
    let res =
        GaussKronrodQuadrature::integrate(|x| 1.0 / x.abs().sqrt(), 0.0, 1.0, 1e-8, 1e-10, 10);
    assert!(matches!(
        res,
        Err(CalculusError::MaxRecursionDepthExceeded { depth: 10 })
    ));
}
