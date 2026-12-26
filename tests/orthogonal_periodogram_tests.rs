// Copyright (c) 2026 the Sarita project authors
//! Integration tests for OrthogonalTransforms (fast DCT-II/III, DST-II, Haar DWT) and the
//! Bartlett / Welch / Blackman–Tukey periodograms.

use std::f64::consts::PI;

use sarita_math::{
    OrthogonalTransforms, Periodogram, SpectralSignalProcessing, SpectralWindowKind,
};

fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        })
        .collect()
}

fn naive_dct_ii(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    (0..x.len())
        .map(|k| {
            let s: f64 = x
                .iter()
                .enumerate()
                .map(|(m, &v)| v * (PI * k as f64 * (m as f64 + 0.5) / n).cos())
                .sum();
            s * if k == 0 {
                (1.0 / n).sqrt()
            } else {
                (2.0 / n).sqrt()
            }
        })
        .collect()
}

fn naive_dst_ii(x: &[f64]) -> Vec<f64> {
    let len = x.len();
    let n = len as f64;
    (0..len)
        .map(|k| {
            let s: f64 = x
                .iter()
                .enumerate()
                .map(|(m, &v)| v * (PI * (k + 1) as f64 * (m as f64 + 0.5) / n).sin())
                .sum();
            s * if k == len - 1 {
                (1.0 / n).sqrt()
            } else {
                (2.0 / n).sqrt()
            }
        })
        .collect()
}

fn max_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn test_fast_dct_dst_match_definitions_and_invert() {
    for n in 1..=48 {
        let x = noise(n, n as u64);
        let c = OrthogonalTransforms::dct_ii(&x);
        assert!(max_err(&c, &naive_dct_ii(&x)) < 1e-13, "dct_ii n={n}");
        assert!(
            max_err(&OrthogonalTransforms::dct_iii(&c), &x) < 1e-13,
            "dct_iii n={n}"
        );
        assert!(
            max_err(&OrthogonalTransforms::dst_ii(&x), &naive_dst_ii(&x)) < 1e-13,
            "dst n={n}"
        );
        // The legacy Mathematica-style entry points agree with the fast transforms.
        assert!(max_err(&SpectralSignalProcessing::fourier_dct(&x, 2), &c) < 1e-13);
        assert!(max_err(&SpectralSignalProcessing::fourier_dct(&c, 3), &x) < 1e-13);
        assert!(
            max_err(
                &SpectralSignalProcessing::fourier_dst(&x),
                &naive_dst_ii(&x)
            ) < 1e-13
        );
    }
}

#[test]
fn test_haar_round_trip_energy_and_known_values() {
    let x = noise(64, 3);
    for levels in 1..=6 {
        let d = OrthogonalTransforms::haar_forward(&x, levels).expect("valid length");
        assert_eq!(d.details.len(), levels);
        assert_eq!(d.approximation.len(), 64 >> levels);
        let back = OrthogonalTransforms::haar_inverse(&d).expect("consistent shapes");
        assert!(max_err(&back, &x) < 1e-14, "levels={levels}");
        // Orthonormal: Parseval's identity.
        let e_in: f64 = x.iter().map(|v| v * v).sum();
        let e_out: f64 = d
            .approximation
            .iter()
            .chain(d.details.iter().flatten())
            .map(|v| v * v)
            .sum();
        assert!((e_in - e_out).abs() < 1e-13);
    }
    // [1, 3, 5, 7] one level: a = [4, 12]/√2, d = [-2, -2]/√2.
    let d = OrthogonalTransforms::haar_forward(&[1.0, 3.0, 5.0, 7.0], 1).expect("valid");
    let r2 = std::f64::consts::SQRT_2;
    assert!(max_err(&d.approximation, &[4.0 / r2, 12.0 / r2]) < 4e-15);
    assert!(max_err(&d.details[0], &[-2.0 / r2, -2.0 / r2]) < 4e-15);
    // Invalid shapes are rejected, not panicking.
    assert!(OrthogonalTransforms::haar_forward(&[1.0; 6], 2).is_err());
    assert!(OrthogonalTransforms::haar_forward(&[1.0; 8], 0).is_err());
    assert!(OrthogonalTransforms::haar_forward(&[], 1).is_err());
    assert!(OrthogonalTransforms::haar_forward(&[1.0; 8], 200).is_err());
}

#[test]
fn test_periodogram_reductions_to_single_segment() {
    let x = noise(96, 11);
    let rect = SpectralSignalProcessing::periodogram_array(&x, SpectralWindowKind::Rectangular);
    let hann = SpectralSignalProcessing::periodogram_array(&x, SpectralWindowKind::Hann);
    // One full-length segment.
    assert!(max_err(&Periodogram::bartlett(&x, 96).expect("ok"), &rect) < 1e-14);
    assert!(
        max_err(
            &Periodogram::welch(&x, 96, 0, SpectralWindowKind::Hann).expect("ok"),
            &hann
        ) < 1e-14
    );
    // Blackman–Tukey with all lags and no lag window is exactly the rectangular periodogram.
    let bt = Periodogram::blackman_tukey(&x, 95, SpectralWindowKind::Rectangular).expect("ok");
    assert!(
        max_err(&bt, &rect) < 1e-12,
        "bt err {}",
        max_err(&bt, &rect)
    );
}

#[test]
fn test_bartlett_is_average_of_segments_and_welch_reduces_variance() {
    let x = noise(4096, 5);
    let seg = 256;
    let bart = Periodogram::bartlett(&x, seg).expect("ok");
    let mut manual = vec![0.0; seg];
    for k in 0..16 {
        let p = SpectralSignalProcessing::periodogram_array(
            &x[k * seg..(k + 1) * seg],
            SpectralWindowKind::Rectangular,
        );
        manual.iter_mut().zip(p).for_each(|(m, v)| *m += v / 16.0);
    }
    assert!(max_err(&bart, &manual) < 1e-14);

    // White noise: averaged estimators have much lower bin-to-bin variance than a raw periodogram.
    let rel_var = |p: &[f64]| {
        let body = &p[1..p.len() / 2];
        let mean = body.iter().sum::<f64>() / body.len() as f64;
        body.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / body.len() as f64 / (mean * mean)
    };
    let raw = SpectralSignalProcessing::periodogram_array(&x, SpectralWindowKind::Rectangular);
    let welch = Periodogram::welch(&x, seg, seg / 2, SpectralWindowKind::Hann).expect("ok");
    assert!(
        rel_var(&raw) > 0.5,
        "raw periodogram variance ~1 for white noise"
    );
    assert!(rel_var(&bart) < 0.15 && rel_var(&welch) < 0.15);
}

#[test]
fn test_estimators_locate_a_sinusoid_and_reject_bad_parameters() {
    let n = 2048;
    let x: Vec<f64> = (0..n)
        .zip(noise(n, 9))
        .map(|(t, e)| (2.0 * PI * 0.125 * t as f64).sin() + 0.5 * e)
        .collect();
    let argmax = |p: &[f64]| {
        (1..p.len() / 2)
            .max_by(|&a, &b| p[a].total_cmp(&p[b]))
            .unwrap_or(0)
    };
    let welch = Periodogram::welch(&x, 256, 128, SpectralWindowKind::Hann).expect("ok");
    assert_eq!(argmax(&welch), 32); // 0.125 * 256
    let bt = Periodogram::blackman_tukey(&x, 128, SpectralWindowKind::Hann).expect("ok");
    assert_eq!(argmax(&bt), 256); // 0.125 * 2048

    assert!(Periodogram::welch(&x, 0, 0, SpectralWindowKind::Hann).is_err());
    assert!(Periodogram::welch(&x, 64, 64, SpectralWindowKind::Hann).is_err());
    assert!(Periodogram::bartlett(&x, n + 1).is_err());
    assert!(Periodogram::blackman_tukey(&x, n, SpectralWindowKind::Hann).is_err());
    assert!(Periodogram::blackman_tukey(&[], 0, SpectralWindowKind::Hann).is_err());
}
