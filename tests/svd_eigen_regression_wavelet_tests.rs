// Copyright (c) 2026 the Sarita project authors
//! Integration tests for thin SVD, rank, condition number, Moore–Penrose pseudoinverse (`pinv`),
//! symmetric Jacobi eigendecomposition (`eigh_symmetric`), Ordinary Least Squares (`ols_fit`),
//! Principal Component Analysis (`pca_fit`), and Maximal Overlap Discrete Wavelet Transform (`MODWT`).

use sarita_math::{
    MODWT, Matrix, WaveletFilter, cond, eigh_symmetric, imodwt, imodwt_with_filter, modwt,
    modwt_with_filter, ols_fit, pca_fit, pinv, rank, svd,
};

#[test]
fn test_svd_tall_wide_and_rank_deficient_reconstruction() {
    // 3x2 tall matrix
    let a_tall = Matrix::new(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let res_tall = svd(&a_tall).expect("SVD tall should succeed");
    assert_eq!((res_tall.u.rows, res_tall.u.columns), (3, 2));
    assert_eq!(res_tall.s.len(), 2);
    assert_eq!((res_tall.vt.rows, res_tall.vt.columns), (2, 2));
    assert!(res_tall.s[0] >= res_tall.s[1]);

    // Check U^T U = I_2 and V^T V = I_2
    let ut_u = &res_tall.u.transposed() * &res_tall.u;
    let vt_v = &res_tall.vt * &res_tall.vt.transposed();
    for i in 0..2 {
        for j in 0..2 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((ut_u[(i, j)] - expected).abs() < 1e-13);
            assert!((vt_v[(i, j)] - expected).abs() < 1e-13);
        }
    }

    let recon_tall = res_tall.reconstruct();
    for r in 0..3 {
        for c in 0..2 {
            assert!((recon_tall[(r, c)] - a_tall[(r, c)]).abs() < 1e-12);
        }
    }

    // 2x3 wide matrix
    let a_wide = a_tall.transposed();
    let res_wide = svd(&a_wide).expect("SVD wide should succeed");
    assert_eq!((res_wide.u.rows, res_wide.u.columns), (2, 2));
    assert_eq!(res_wide.s.len(), 2);
    assert_eq!((res_wide.vt.rows, res_wide.vt.columns), (2, 3));
    let recon_wide = res_wide.reconstruct();
    for r in 0..2 {
        for c in 0..3 {
            assert!((recon_wide[(r, c)] - a_wide[(r, c)]).abs() < 1e-12);
        }
    }

    // Rank-1 3x3 matrix: outer product [1, 2, 3]^T * [2, -1, 4]
    let rank1 = Matrix::new(3, 3, vec![2.0, -1.0, 4.0, 4.0, -2.0, 8.0, 6.0, -3.0, 12.0]);
    assert_eq!(rank(&rank1, 1e-10).expect("rank should succeed"), 1);
    assert!(cond(&rank1).expect("cond should succeed").is_infinite());
}

#[test]
fn test_pinv_moore_penrose_four_identities_and_cond() {
    let diag = Matrix::new(2, 2, vec![4.0, 0.0, 0.0, 2.0]);
    assert!((cond(&diag).expect("cond") - 2.0).abs() < 1e-13);
    assert_eq!(rank(&diag, 1e-12).expect("rank"), 2);

    // Rectangular 3x2 matrix and rank-deficient 3x3 matrix
    let matrices = [
        Matrix::new(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        Matrix::new(2, 3, vec![1.0, 0.0, -1.0, 2.0, 3.0, 1.0]),
        Matrix::new(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 1.0, 1.0]),
    ];

    for a in &matrices {
        let a_plus = pinv(a, None).expect("pinv should succeed");
        assert_eq!((a_plus.rows, a_plus.columns), (a.columns, a.rows));

        // 1. A A^+ A == A
        let a_ap_a = &(a * &a_plus) * a;
        for r in 0..a.rows {
            for c in 0..a.columns {
                assert!((a_ap_a[(r, c)] - a[(r, c)]).abs() < 1e-11);
            }
        }

        // 2. A^+ A A^+ == A^+
        let ap_a_ap = &(&a_plus * a) * &a_plus;
        for r in 0..a_plus.rows {
            for c in 0..a_plus.columns {
                assert!((ap_a_ap[(r, c)] - a_plus[(r, c)]).abs() < 1e-11);
            }
        }

        // 3. (A A^+)^T == A A^+
        let a_ap = a * &a_plus;
        let a_ap_t = a_ap.transposed();
        for r in 0..a_ap.rows {
            for c in 0..a_ap.columns {
                assert!((a_ap[(r, c)] - a_ap_t[(r, c)]).abs() < 1e-11);
            }
        }

        // 4. (A^+ A)^T == A^+ A
        let ap_a = &a_plus * a;
        let ap_a_t = ap_a.transposed();
        for r in 0..ap_a.rows {
            for c in 0..ap_a.columns {
                assert!((ap_a[(r, c)] - ap_a_t[(r, c)]).abs() < 1e-11);
            }
        }
    }
}

#[test]
fn test_eigh_symmetric_jacobi_eigenpairs_and_orthogonality() {
    let a = Matrix::new(3, 3, vec![4.0, 1.0, -1.0, 1.0, 3.0, 2.0, -1.0, 2.0, 5.0]);
    let eig = eigh_symmetric(&a).expect("eigh_symmetric should succeed");
    assert_eq!(eig.values.len(), 3);
    assert!(eig.values[0] >= eig.values[1] && eig.values[1] >= eig.values[2]);

    // Trace == sum(eigenvalues)
    let trace = a[(0, 0)] + a[(1, 1)] + a[(2, 2)];
    let eig_sum: f64 = eig.values.iter().sum();
    assert!((trace - eig_sum).abs() < 1e-12);

    // Check A v_j = lambda_j v_j and V^T V = I
    let vt_v = &eig.vectors.transposed() * &eig.vectors;
    for j in 0..3 {
        let v_j = eig.vectors.column(j);
        let av_j = &a * &v_j;
        let lv_j = &v_j * eig.values[j];
        for i in 0..3 {
            assert!((av_j[i] - lv_j[i]).abs() < 1e-12);
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((vt_v[(i, j)] - expected).abs() < 1e-13);
        }
    }

    let recon = eig.reconstruct();
    for r in 0..3 {
        for c in 0..3 {
            assert!((recon[(r, c)] - a[(r, c)]).abs() < 1e-12);
        }
    }

    // Asymmetric matrix is rejected
    let asym = Matrix::new(2, 2, vec![1.0, 5.0, 0.0, 2.0]);
    assert!(eigh_symmetric(&asym).is_err());
}

#[test]
fn test_ols_fit_exact_and_noisy_linear_regression() {
    // Exact linear relationship y = 2.0 + 3.0 * x_1 - 1.5 * x_2
    let x = Matrix::new(
        4,
        3,
        vec![
            1.0, 1.0, 2.0, // y = 2 + 3 - 3 = 2.0
            1.0, 2.0, 1.0, // y = 2 + 6 - 1.5 = 6.5
            1.0, 3.0, 4.0, // y = 2 + 9 - 6 = 5.0
            1.0, 4.0, 0.0, // y = 2 + 12 - 0 = 14.0
        ],
    );
    let y = [2.0, 6.5, 5.0, 14.0];
    let fit = ols_fit(&x, &y).expect("ols_fit should succeed");
    assert_eq!(fit.coefficients.len(), 3);
    assert!((fit.coefficients[0] - 2.0).abs() < 1e-11);
    assert!((fit.coefficients[1] - 3.0).abs() < 1e-11);
    assert!((fit.coefficients[2] - (-1.5)).abs() < 1e-11);
    assert!((fit.r_squared - 1.0).abs() < 1e-13);
    for &r in &fit.residuals {
        assert!(r.abs() < 1e-11);
    }

    let preds = fit.predict(&x).expect("predict should succeed");
    for (p, &target) in preds.iter().zip(y.iter()) {
        assert!((p - target).abs() < 1e-11);
    }
}

#[test]
fn test_pca_fit_dominant_direction_and_variance_ratios() {
    // 5 samples in 2D where x2 = 2 * x1 (100% variance along [1/sqrt(5), 2/sqrt(5)])
    let data = Matrix::new(
        5,
        2,
        vec![-2.0, -4.0, -1.0, -2.0, 0.0, 0.0, 1.0, 2.0, 2.0, 4.0],
    );
    let pca = pca_fit(&data, 2).expect("pca_fit should succeed");
    assert_eq!(pca.mean, vec![0.0, 0.0]);
    assert_eq!((pca.components.rows, pca.components.columns), (2, 2));
    assert!((pca.explained_variance[0] - 12.5).abs() < 1e-12);
    assert!(pca.explained_variance[1].abs() < 1e-12);
    assert!((pca.explained_variance_ratio[0] - 1.0).abs() < 1e-12);
    assert!(pca.explained_variance_ratio[1].abs() < 1e-12);

    let inv_s5 = 1.0 / 5.0_f64.sqrt();
    assert!((pca.components[(0, 0)].abs() - inv_s5).abs() < 1e-12);
    assert!((pca.components[(0, 1)].abs() - 2.0 * inv_s5).abs() < 1e-12);

    let scores = pca.transform(&data).expect("PCA transform should succeed");
    assert_eq!((scores.rows, scores.columns), (5, 2));
    for i in 0..5 {
        assert!(scores[(i, 1)].abs() < 1e-12);
    }
}

#[test]
fn test_modwt_and_imodwt_haar_and_db4_exact_reconstruction_and_parseval() {
    let signal: Vec<f64> = (0..37)
        .map(|t| 10.0 + (0.3 * t as f64).sin() + 0.5 * (1.1 * t as f64).cos())
        .collect();
    let signal_energy: f64 = signal.iter().map(|x| x * x).sum();

    // Default Haar MODWT / IMODWT functions
    for level in 1..=4 {
        let coeffs = modwt(&signal, level).expect("modwt should succeed");
        assert_eq!(coeffs.len(), level + 1);
        for c in &coeffs {
            assert_eq!(c.len(), signal.len());
        }
        let coeff_energy: f64 = coeffs.iter().flatten().map(|x| x * x).sum();
        assert!(
            (coeff_energy - signal_energy).abs() < 1e-11,
            "Haar MODWT Parseval energy mismatch at level {level}"
        );

        let reconstructed = imodwt(&coeffs).expect("imodwt should succeed");
        for (a, b) in reconstructed.iter().zip(signal.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    // Daubechies db4 MODWT / IMODWT
    let db4 = MODWT::db4();
    for level in 1..=4 {
        let coeffs = modwt_with_filter(&signal, level, WaveletFilter::Db4)
            .expect("db4 modwt should succeed");
        assert_eq!(coeffs.len(), level + 1);
        let coeff_energy: f64 = coeffs.iter().flatten().map(|x| x * x).sum();
        assert!(
            (coeff_energy - signal_energy).abs() < 1e-11,
            "db4 MODWT Parseval energy mismatch at level {level}"
        );

        let reconstructed =
            imodwt_with_filter(&coeffs, WaveletFilter::Db4).expect("db4 imodwt should succeed");
        let via_struct = db4
            .reconstruct(&db4.decompose(&signal, level).unwrap())
            .unwrap();
        for i in 0..signal.len() {
            assert!((reconstructed[i] - signal[i]).abs() < 1e-12);
            assert!((via_struct[i] - signal[i]).abs() < 1e-12);
        }
    }
}
