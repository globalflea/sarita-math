// Copyright (c) 2026 the Sarita project authors
//! Integration tests for the arbitrary-length FFT (radix-2 + Bluestein) and the spectral
//! routines rewired onto it, checked against a naive O(N²) reference DFT.

use std::f64::consts::PI;

use sarita_math::{FourierAnalysis, SpectralSignalProcessing};

/// Reference DFT X_k = Σ x_n e^{-2πikn/N}.
fn naive_dft(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    let (mut xr, mut xi) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..n {
        for j in 0..n {
            // Reduce k*j mod n first so the angle stays accurate.
            let a = -2.0 * PI * (((k * j) % n) as f64) / (n as f64);
            xr[k] += re[j] * a.cos() - im[j] * a.sin();
            xi[k] += re[j] * a.sin() + im[j] * a.cos();
        }
    }
    (xr, xi)
}

fn signal(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    let re = (0..n).map(|_| next()).collect();
    let im = (0..n).map(|_| next()).collect();
    (re, im)
}

fn max_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn test_fft_matches_naive_dft_for_all_small_lengths() {
    for n in 1..=80 {
        let (re, im) = signal(n, n as u64);
        let (fr, fi) = FourierAnalysis::forward(&re, &im);
        let (nr, ni) = naive_dft(&re, &im);
        let tol = 1e-12 * (n as f64);
        assert!(
            max_err(&fr, &nr) < tol,
            "n={n} real err {}",
            max_err(&fr, &nr)
        );
        assert!(
            max_err(&fi, &ni) < tol,
            "n={n} imag err {}",
            max_err(&fi, &ni)
        );
    }
}

#[test]
fn test_fft_large_primes_and_round_trip() {
    for &n in &[257usize, 1009, 4096, 4099] {
        let (re, im) = signal(n, 7 + n as u64);
        let (fr, fi) = FourierAnalysis::forward(&re, &im);
        let (nr, ni) = naive_dft(&re, &im);
        assert!(
            max_err(&fr, &nr) < 1e-10 && max_err(&fi, &ni) < 1e-10,
            "n={n}"
        );
        let (br, bi) = FourierAnalysis::inverse(&fr, &fi);
        assert!(
            max_err(&br, &re) < 1e-13 && max_err(&bi, &im) < 1e-13,
            "round trip n={n}"
        );
    }
    // Empty and length-1 are identity-like.
    assert_eq!(FourierAnalysis::forward(&[], &[]), (vec![], vec![]));
    assert_eq!(
        FourierAnalysis::forward(&[3.0], &[]),
        (vec![3.0], vec![0.0])
    );
}

#[test]
fn test_fft_scales_to_large_prime_lengths() {
    // 100_003 is prime: forces Bluestein. A naive DFT would take ~10^10 operations.
    let n = 100_003;
    let re: Vec<f64> = (0..n)
        .map(|t| (2.0 * PI * 17.0 * t as f64 / n as f64).cos())
        .collect();
    let (fr, fi) = FourierAnalysis::forward(&re, &[]);
    // A pure cosine with 17 cycles puts N/2 into bins 17 and N-17, ~0 elsewhere.
    assert!((fr[17] - n as f64 / 2.0).abs() < 1e-6 * n as f64);
    assert!((fr[n - 17] - n as f64 / 2.0).abs() < 1e-6 * n as f64);
    assert!(fr[18].abs() < 1e-6 * n as f64 && fi[17].abs() < 1e-6 * n as f64);
}

#[test]
fn test_mathematica_fourier_and_inverse_conventions() {
    // F_s = 1/√N Σ u_r e^{+2πirs/N}; InverseFourier uses e^{-...}.
    for &n in &[5usize, 8, 12, 31] {
        let (u, _) = signal(n, 99 + n as u64);
        let spec = SpectralSignalProcessing::fourier(&u);
        let (xr, xi) = naive_dft(&u, &vec![0.0; n]);
        let scale = 1.0 / (n as f64).sqrt();
        for s in 0..n {
            assert!((spec.real[s] - xr[s] * scale).abs() < 1e-12);
            assert!((spec.imag[s] + xi[s] * scale).abs() < 1e-12);
        }
        let back = SpectralSignalProcessing::inverse_fourier(&spec.real, Some(&spec.imag));
        assert!(max_err(&back, &u) < 1e-12, "n={n}");
    }
}

#[test]
fn test_hilbert_quadrature_sign_and_odd_lengths() {
    // For x = sin(ωt) over whole cycles, H{x} = -cos(ωt); check interior samples for even and odd n.
    for &(n, cycles) in &[(128usize, 8.0), (127, 8.0), (255, 10.0)] {
        let w = 2.0 * PI * cycles / n as f64;
        let x: Vec<f64> = (0..n).map(|t| (w * t as f64).sin()).collect();
        let h = SpectralSignalProcessing::hilbert_transform(&x);
        let err = (n / 4..3 * n / 4)
            .map(|t| (h.quadrature[t] + (w * t as f64).cos()).abs())
            .fold(0.0, f64::max);
        assert!(err < 0.08, "n={n} max interior error {err}");
        // Envelope of a unit sinusoid is ≈ 1 away from the edges.
        assert!((h.instantaneous_envelope[n / 2] - 1.0).abs() < 0.08);
    }
}
