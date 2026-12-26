// Copyright (c) 2026 the Sarita project authors
//! Integration tests for dense linear algebra, LU, Cholesky, and QR decompositions.

use sarita_math::{
    CholeskyDecomposition, LUDecomposition, LinearAlgebraError, Matrix, QRDecomposition, Vector,
};

#[test]
fn test_vector_arithmetic_and_norms() {
    let v1 = Vector::new(vec![1.0, 2.0, 3.0]);
    let v2 = Vector::new(vec![4.0, 5.0, 6.0]);

    assert_eq!(v1.count(), 3);
    assert!(!v1.is_empty());

    let dot = v1.dot(&v2);
    assert!((dot - 32.0).abs() < 1e-12);

    let v3 = Vector::new(vec![3.0, 4.0]);
    assert!((v3.norm() - 5.0).abs() < 1e-12);

    assert_eq!(&v1 + &v2, Vector::new(vec![5.0, 7.0, 9.0]));
    assert_eq!(&v2 - &v1, Vector::new(vec![3.0, 3.0, 3.0]));
    assert_eq!(&v1 * 2.0, Vector::new(vec![2.0, 4.0, 6.0]));
    assert_eq!(2.0 * &v1, Vector::new(vec![2.0, 4.0, 6.0]));
    assert_eq!(&(&v1 * 2.0) / 2.0, v1);
    assert_eq!(-v1.clone(), Vector::new(vec![-1.0, -2.0, -3.0]));
}

#[test]
fn test_matrix_multiplication_and_transposition() {
    let a = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let b = Matrix::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]);

    let c = &a * &b;
    assert!((c[(0, 0)] - 19.0).abs() < 1e-12);
    assert!((c[(0, 1)] - 22.0).abs() < 1e-12);
    assert!((c[(1, 0)] - 43.0).abs() < 1e-12);
    assert!((c[(1, 1)] - 50.0).abs() < 1e-12);

    let at = a.transposed();
    assert!((at[(0, 0)] - 1.0).abs() < 1e-12);
    assert!((at[(0, 1)] - 3.0).abs() < 1e-12);
    assert!((at[(1, 0)] - 2.0).abs() < 1e-12);
    assert!((at[(1, 1)] - 4.0).abs() < 1e-12);

    let v = Vector::new(vec![1.0, 1.0]);
    let av = &a * &v;
    assert!((av[0] - 3.0).abs() < 1e-12);
    assert!((av[1] - 7.0).abs() < 1e-12);
}

#[test]
fn test_lu_decomposition_determinant_and_solve() {
    let a = Matrix::new(2, 2, vec![4.0, 3.0, 6.0, 3.0]);
    let lu = LUDecomposition::new(&a).expect("LU should succeed");

    assert!((lu.determinant() - (-6.0)).abs() < 1e-10);

    let b = Vector::new(vec![10.0, 12.0]);
    let x = lu.solve(&b).expect("LU solve should succeed");
    assert!((x[0] - 1.0).abs() < 1e-10);
    assert!((x[1] - 2.0).abs() < 1e-10);

    let inv = lu.inverse().expect("LU inverse should succeed");
    let prod = &a * &inv;
    assert!((prod[(0, 0)] - 1.0).abs() < 1e-10);
    assert!((prod[(0, 1)] - 0.0).abs() < 1e-10);
    assert!((prod[(1, 0)] - 0.0).abs() < 1e-10);
    assert!((prod[(1, 1)] - 1.0).abs() < 1e-10);
}

#[test]
fn test_cholesky_decomposition_and_ref_bug_math_010_symmetry_check() {
    let a = Matrix::new(2, 2, vec![4.0, 2.0, 2.0, 3.0]);
    let chol = CholeskyDecomposition::new(&a).expect("Cholesky should succeed");

    assert!((chol.determinant() - 8.0).abs() < 1e-10);

    let b = Vector::new(vec![8.0, 8.0]);
    let x = chol.solve(&b).expect("Cholesky solve should succeed");
    assert!((x[0] - 1.0).abs() < 1e-10);
    assert!((x[1] - 2.0).abs() < 1e-10);

    let non_pd = Matrix::new(2, 2, vec![-1.0, 0.0, 0.0, 2.0]);
    assert_eq!(
        CholeskyDecomposition::new(&non_pd),
        Err(LinearAlgebraError::NotPositiveDefinite)
    );

    // REF-BUG-MATH-010: Non-symmetric matrix with positive lower triangle must be rejected
    let asymmetric = Matrix::new(2, 2, vec![4.0, 99.0, 2.0, 3.0]);
    assert_eq!(
        CholeskyDecomposition::new(&asymmetric),
        Err(LinearAlgebraError::NotPositiveDefinite)
    );
}

#[test]
fn test_qr_decomposition_and_ref_bug_math_009_modified_gram_schmidt() {
    let a = Matrix::new(3, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0]);
    let qr = QRDecomposition::new(&a).expect("QR should succeed");

    assert_eq!((qr.q.rows, qr.q.columns), (3, 2));
    assert_eq!((qr.r.rows, qr.r.columns), (2, 2));

    let y = Vector::new(vec![6.0, 5.0, 7.0]);
    let beta = qr.solve_least_squares(&y).expect("LS solve should succeed");
    assert!((beta[0] - 5.0).abs() < 1e-10);
    assert!((beta[1] - 0.5).abs() < 1e-10);

    // REF-BUG-MATH-009: Ill-conditioned 4x4 Hilbert matrix Q^T * Q orthogonality check
    let mut h_data = Vec::with_capacity(16);
    for i in 0..4 {
        for j in 0..4 {
            h_data.push(1.0 / ((i + j + 1) as f64));
        }
    }
    let hilbert = Matrix::new(4, 4, h_data);
    let qr_h = QRDecomposition::new(&hilbert).expect("Hilbert QR should succeed");
    let qt_q = &qr_h.q.transposed() * &qr_h.q;
    for i in 0..4 {
        for j in 0..4 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (qt_q[(i, j)] - expected).abs() < 1e-11,
                "Modified Gram-Schmidt Q^T Q[{i},{j}] = {}, expected {expected}",
                qt_q[(i, j)]
            );
        }
    }
}
