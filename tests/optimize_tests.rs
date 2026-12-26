// Copyright (c) 2026 the Sarita project authors
//! Integration tests for L-BFGS, Nelder-Mead, and backtracking line search.

use sarita_math::{
    LBFGSSolver, NelderMeadSolver, OptimizationError, StrongWolfeLineSearch, Vector,
};

#[test]
fn test_lbfgs_quadratic_bowl() {
    let solver = LBFGSSolver::new(10, 1e-6, 500, StrongWolfeLineSearch::default());
    let result = solver
        .minimize(
            |v| {
                let dx = v[0] - 2.0;
                let dy = v[1] - 3.0;
                dx * dx + dy * dy
            },
            &Vector::new(vec![0.0, 0.0]),
        )
        .expect("L-BFGS quadratic minimization should succeed");

    assert!(result.is_converged);
    assert!((result.solution[0] - 2.0).abs() < 1e-5);
    assert!((result.solution[1] - 3.0).abs() < 1e-5);
    assert!(result.minimum_value.abs() < 1e-10);
}

#[test]
fn test_lbfgs_rosenbrock_and_ref_bug_math_003_and_012() {
    let solver = LBFGSSolver::new(10, 1e-4, 1000, StrongWolfeLineSearch::default());
    let result = solver
        .minimize(
            |v| {
                let term1 = 1.0 - v[0];
                let term2 = v[1] - v[0] * v[0];
                term1 * term1 + 100.0 * term2 * term2
            },
            &Vector::new(vec![-1.2, 1.0]),
        )
        .expect("L-BFGS Rosenbrock minimization should succeed");

    assert!(result.is_converged);
    assert!((result.solution[0] - 1.0).abs() < 1e-3);
    assert!((result.solution[1] - 1.0).abs() < 1e-3);
    assert!(result.minimum_value < 1e-5);
    assert!(result.function_evaluations > result.iterations);
}

#[test]
fn test_nelder_mead_and_ref_bug_math_006_degenerate_simplex() {
    let solver = NelderMeadSolver::new(1e-5, 1000, 1.0, 2.0, 0.5, 0.5);
    let result = solver
        .minimize(
            |v| {
                let dx = v[0] - 5.0;
                let dy = v[1] + 4.0;
                dx * dx + dy * dy
            },
            &Vector::new(vec![0.0, 0.0]),
        )
        .expect("Nelder-Mead minimization should succeed");

    assert!(result.is_converged);
    assert!((result.solution[0] - 5.0).abs() < 1e-4);
    assert!((result.solution[1] - (-4.0)).abs() < 1e-4);

    // REF-BUG-MATH-006: Empty initial vector must return DegenerateSimplex error
    assert_eq!(
        solver.minimize(|_| 0.0, &Vector::new(vec![])),
        Err(OptimizationError::DegenerateSimplex)
    );
}

#[test]
fn test_strong_wolfe_conditions_hold_on_accepted_step() {
    // f(x) = Σ (x_i^4 - 3 x_i^2 + x_i): non-quadratic, so the first trial step is not accepted blindly.
    let f = |v: &Vector| {
        v.as_slice()
            .iter()
            .map(|x| x.powi(4) - 3.0 * x * x + x)
            .sum::<f64>()
    };
    let grad = |v: &Vector| {
        Vector::new(
            v.as_slice()
                .iter()
                .map(|x| 4.0 * x.powi(3) - 6.0 * x + 1.0)
                .collect::<Vec<_>>(),
        )
    };
    let ls = StrongWolfeLineSearch::default();
    let x = Vector::new(vec![2.0, -0.3, 0.7]);
    let g0 = grad(&x);
    let d = -&g0;
    let mut fg = |z: &Vector| (f(z), grad(z));
    let step = ls
        .search(&mut fg, &x, &d, f(&x), &g0, 1.0)
        .expect("descent direction");
    let slope0 = g0.dot(&d);
    assert!(
        step.value <= f(&x) + ls.c1 * step.step * slope0,
        "sufficient decrease"
    );
    assert!(
        step.gradient.dot(&d).abs() <= -ls.c2 * slope0,
        "strong curvature"
    );
    // An ascent direction is rejected.
    assert!(matches!(
        ls.search(&mut fg, &x, &g0, f(&x), &g0, 1.0),
        Err(OptimizationError::LineSearchFailed { .. })
    ));
}

#[test]
fn test_lbfgs_low_curvature_and_exact_evaluation_count() {
    // REF-BUG-MATH-003 regression: identity-based damping used to stall on low-curvature bowls.
    let calls = std::cell::Cell::new(0usize);
    let f = |v: &Vector| {
        calls.set(calls.get() + 1);
        1e-3 * v.as_slice().iter().map(|x| (x - 50.0).powi(2)).sum::<f64>()
    };
    let grad = |v: &Vector| {
        Vector::new(
            v.as_slice()
                .iter()
                .map(|x| 2e-3 * (x - 50.0))
                .collect::<Vec<_>>(),
        )
    };
    let result = LBFGSSolver::default()
        .minimize_with_gradient(f, grad, &Vector::new(vec![0.0; 4]))
        .expect("infallible");
    assert!(result.is_converged && result.iterations < 20);
    assert!(
        result
            .solution
            .as_slice()
            .iter()
            .all(|x| (x - 50.0).abs() < 1e-6)
    );
    // REF-BUG-MATH-012: reported evaluations equal actual objective calls, also with FD gradients.
    assert_eq!(result.function_evaluations, calls.get());
    calls.set(0);
    let fd = LBFGSSolver::default()
        .minimize(f, &Vector::new(vec![0.0; 3]))
        .expect("infallible");
    assert_eq!(fd.function_evaluations, calls.get());
}

#[test]
fn test_lbfgs_extended_rosenbrock_and_non_smooth_input() {
    let n = 20;
    let f = |v: &Vector| {
        let x = v.as_slice();
        (0..x.len() - 1)
            .map(|i| 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2))
            .sum::<f64>()
    };
    let grad = |v: &Vector| {
        let x = v.as_slice();
        let mut g = vec![0.0; x.len()];
        for i in 0..x.len() - 1 {
            let t = x[i + 1] - x[i] * x[i];
            g[i] += -400.0 * x[i] * t - 2.0 * (1.0 - x[i]);
            g[i + 1] += 200.0 * t;
        }
        Vector::new(g)
    };
    let solver = LBFGSSolver::new(10, 1e-8, 2000, StrongWolfeLineSearch::default());
    let x0 = Vector::new(
        (0..n)
            .map(|i| if i % 2 == 0 { -1.2 } else { 1.0 })
            .collect::<Vec<_>>(),
    );
    let result = solver
        .minimize_with_gradient(f, grad, &x0)
        .expect("infallible");
    assert!(result.is_converged, "iterations {}", result.iterations);
    assert!(
        result
            .solution
            .as_slice()
            .iter()
            .all(|x| (x - 1.0).abs() < 1e-6)
    );

    // |x| has a kink at the minimum: the solver must stop gracefully with a valid point, not error.
    let kink = LBFGSSolver::default()
        .minimize(|v| v[0].abs() + v[1].abs(), &Vector::new(vec![3.0, -2.0]))
        .expect("infallible");
    assert!(kink.minimum_value < 1e-4, "value {}", kink.minimum_value);
}
