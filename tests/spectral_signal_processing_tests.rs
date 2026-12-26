// Copyright (c) 2026 the Sarita project authors
//! Integration tests for Fourier, DCT/DST, Hilbert, Burg MEM, Coherence, SpectralDistance, and SSA.

use std::f64::consts::PI;

use sarita_math::{SpectralDistanceMethod, SpectralSignalProcessing, SpectralWindowKind};

#[test]
fn test_fourier_and_dct_round_trip() {
    let signal = [10.0, 12.5, 15.0, 14.0, 11.0, 9.5, 13.0, 16.5];
    let spec = SpectralSignalProcessing::fourier(&signal);
    let reconstructed = SpectralSignalProcessing::inverse_fourier(&spec.real, Some(&spec.imag));

    assert_eq!(reconstructed.len(), signal.len());
    for (rec, &orig) in reconstructed.iter().zip(signal.iter()) {
        assert!((rec - orig).abs() < 1e-10);
    }

    let dct2 = SpectralSignalProcessing::fourier_dct(&signal, 2);
    let dct3 = SpectralSignalProcessing::fourier_dct(&dct2, 3);
    for (rec, &orig) in dct3.iter().zip(signal.iter()) {
        assert!((rec - orig).abs() < 1e-10);
    }

    let dst = SpectralSignalProcessing::fourier_dst(&signal);
    assert_eq!(dst.len(), signal.len());

    let smoothed = SpectralSignalProcessing::dct_zero_lag_smooth(&signal, 4);
    assert_eq!(smoothed.len(), signal.len());
}

#[test]
fn test_periodogram_spectrogram_and_cepstrum() {
    let n = 64usize;
    let wave: Vec<f64> = (0..n)
        .map(|t| 100.0 + 6.0 * (2.0 * PI * (t as f64) / 16.0).cos())
        .collect();

    let psd = SpectralSignalProcessing::periodogram_array(&wave, SpectralWindowKind::Hann);
    assert_eq!(psd.len(), n);

    let max_idx = psd[1..=(n / 2)]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map_or(0, |(i, _)| i + 1);
    assert!(max_idx.abs_diff(4) <= 1);

    let stft = SpectralSignalProcessing::spectrogram_array(&wave, 32, 8, SpectralWindowKind::Hann);
    assert_eq!(stft.len(), 5);
    assert_eq!(stft[0].len(), 17);

    let cep = SpectralSignalProcessing::cepstrum_array(&wave);
    assert_eq!(cep.len(), n);
}

#[test]
fn test_hilbert_burg_and_cross_coherence() {
    let n = 48usize;
    let leader: Vec<f64> = (0..n)
        .map(|t| 100.0 + 5.0 * (2.0 * PI * (t as f64) / 16.0).cos())
        .collect();
    let follower: Vec<f64> = (0..n)
        .map(|t| 80.0 + 4.0 * (2.0 * PI * ((t as f64) - 2.0) / 16.0).cos())
        .collect();

    let hilbert = SpectralSignalProcessing::hilbert_transform(&leader);
    assert_eq!(hilbert.instantaneous_phase_degrees.len(), n);
    let mid_period = hilbert.instantaneous_period_bars[n / 2];
    assert!((mid_period - 16.0).abs() < 3.0);

    let burg = SpectralSignalProcessing::autoregressive_spectrum(&leader, 10, 4.0, 64.0, 60);
    assert!((burg.dominant_period_bars - 16.0).abs() < 2.5);

    let cross = SpectralSignalProcessing::cross_spectral_lead_lag(&leader, &follower)
        .expect("Expected non-None CrossSpectralLeadLagResult");
    assert!(cross.coherence_at_dominant_period > 0.85);
    assert!((cross.dominant_shared_period_bars - 16.0).abs() <= 2.0);
    assert!((cross.lead_lag_bars_at_dominant_period - 2.0).abs() < 1.0);
}

#[test]
fn test_spectral_distance_and_ssa() {
    let n = 64usize;
    let wave20: Vec<f64> = (0..n)
        .map(|t| 100.0 + 0.4 * (t as f64) + 5.0 * (2.0 * PI * (t as f64) / 20.0).cos())
        .collect();
    let wave21: Vec<f64> = (0..n)
        .map(|t| 100.0 + 0.4 * (t as f64) + 5.0 * (2.0 * PI * (t as f64) / 21.0).cos())
        .collect();
    let wave7: Vec<f64> = (0..n)
        .map(|t| 100.0 + 0.4 * (t as f64) + 5.0 * (2.0 * PI * (t as f64) / 7.0).cos())
        .collect();

    for method in SpectralDistanceMethod::all() {
        let (_, sim_near) = SpectralSignalProcessing::spectral_distance(&wave20, &wave21, method);
        let (_, sim_far) = SpectralSignalProcessing::spectral_distance(&wave20, &wave7, method);
        assert!(sim_near > sim_far);
    }

    let (_, w_near_sim) = SpectralSignalProcessing::spectral_distance(
        &wave20,
        &wave21,
        SpectralDistanceMethod::Wasserstein,
    );
    assert!(w_near_sim > 75.0);

    let ssa = SpectralSignalProcessing::singular_spectrum_analysis(&wave20, 16, 3);
    assert_eq!(ssa.trend_component.len(), n);
    assert_eq!(ssa.oscillatory_component.len(), n);
    assert!(ssa.explained_variance_pct.first().copied().unwrap_or(0.0) > 50.0);
}

#[test]
fn test_ssa_singular_values_match_reference_eigensolver() {
    // Reference: numpy.linalg.eigvalsh of the L x L lag-covariance (n = 200, L = 40).
    let sig: Vec<f64> = (0..200)
        .map(|t| {
            let tf = t as f64;
            100.0
                + 0.3 * tf
                + 5.0 * (0.31 * tf).sin()
                + 2.0 * (1.7 * tf).cos()
                + ((t * 7919 % 101) as f64) * 0.05
        })
        .collect();
    let d = SpectralSignalProcessing::singular_spectrum_analysis(&sig, 40, 3);
    let expected = [
        10_684.115_854_9,
        201.737_154_74,
        200.098_461_39,
        82.006_509_45,
        80.076_163_76,
    ];
    for (got, want) in d.singular_values.iter().zip(expected) {
        assert!(((got - want) / want).abs() < 1e-8, "sigma {got} vs {want}");
    }
}
