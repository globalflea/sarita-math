// Copyright (c) 2026 the Sarita project authors
//
// periodogram.rs
// sarita_math::linalg
//
// Averaged and lag-windowed power spectral density estimators: Bartlett (non-overlapping
// rectangular segments), Welch (overlapping windowed segments), and Blackman–Tukey
// (windowed biased autocorrelation).

use super::error::LinearAlgebraError;
use super::fft::FourierAnalysis;
use super::spectral::{SpectralSignalProcessing, SpectralWindowKind};

/// Averaged / smoothed power spectral density (PSD) estimators.
///
/// All estimators use the same normalization as
/// [`SpectralSignalProcessing::periodogram_array`]: two-sided PSD over `len` bins at
/// frequencies `s / len` cycles per sample, each segment mean-centered, windowed PSDs divided
/// by the window's mean energy. With a single full-length segment, Bartlett and Welch reduce to
/// `periodogram_array`, and Blackman–Tukey with a rectangular lag window and
/// `max_lag = n - 1` reproduces the rectangular periodogram exactly.
#[derive(Debug, Clone, Copy)]
pub struct Periodogram;

impl Periodogram {
    /// Bartlett's method: average of rectangular periodograms over non-overlapping segments
    /// of length `segment_length` (a trailing partial segment is ignored). Returns
    /// `segment_length` bins.
    ///
    /// # Errors
    /// Returns [`LinearAlgebraError::DimensionMismatch`] if `segment_length` is 0 or exceeds the
    /// signal length.
    pub fn bartlett(signal: &[f64], segment_length: usize) -> Result<Vec<f64>, LinearAlgebraError> {
        Self::welch(signal, segment_length, 0, SpectralWindowKind::Rectangular)
    }

    /// Welch's method: average of windowed periodograms over segments of length
    /// `segment_length` overlapping by `overlap` samples (a trailing partial segment is ignored).
    /// Returns `segment_length` bins.
    ///
    /// # Errors
    /// Returns [`LinearAlgebraError::DimensionMismatch`] if `segment_length` is 0, exceeds the
    /// signal length, or `overlap >= segment_length`.
    pub fn welch(
        signal: &[f64],
        segment_length: usize,
        overlap: usize,
        window: SpectralWindowKind,
    ) -> Result<Vec<f64>, LinearAlgebraError> {
        let n = signal.len();
        if segment_length == 0 || segment_length > n || overlap >= segment_length {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: format!("0 < segment_length <= {n} and overlap < segment_length"),
                actual: format!("segment_length {segment_length}, overlap {overlap}"),
            });
        }
        let step = segment_length - overlap;
        let mut sum = vec![0.0; segment_length];
        let mut segments = 0usize;
        let mut start = 0;
        while start + segment_length <= n {
            let psd = SpectralSignalProcessing::periodogram_array(
                &signal[start..start + segment_length],
                window,
            );
            sum.iter_mut().zip(psd).for_each(|(s, p)| *s += p);
            segments += 1;
            start += step;
        }
        let inv = 1.0 / segments as f64;
        Ok(sum.into_iter().map(|s| s * inv).collect())
    }

    /// Blackman–Tukey estimator: Fourier transform of the lag-windowed biased autocorrelation
    /// $\hat r_k = \frac1N \sum_t \tilde x_t \tilde x_{t+k}$ (mean-removed) up to `max_lag`:
    /// $$\hat S_s = \sum_{|k| \le M} w_k \hat r_{|k|} e^{-2\pi i s k / N}.$$
    /// The lag window `w` is `lag_window` of length $2M+1$ centred on lag 0. Returns `n` bins.
    ///
    /// # Errors
    /// Returns [`LinearAlgebraError::DimensionMismatch`] if the signal is empty or
    /// `max_lag >= n`.
    pub fn blackman_tukey(
        signal: &[f64],
        max_lag: usize,
        lag_window: SpectralWindowKind,
    ) -> Result<Vec<f64>, LinearAlgebraError> {
        let n = signal.len();
        if n == 0 || max_lag >= n {
            return Err(LinearAlgebraError::DimensionMismatch {
                expected: format!("non-empty signal and max_lag < {n}"),
                actual: format!("max_lag {max_lag}"),
            });
        }
        let r = Self::biased_autocorrelation(signal);
        let w = lag_window.weights(2 * max_lag + 1);
        // Circular lag sequence c_j (lag k at index k, lag -k at index n - k).
        let mut c = vec![0.0; n];
        c[0] = w[max_lag] * r[0];
        for k in 1..=max_lag {
            let v = w[max_lag + k] * r[k];
            c[k] += v;
            c[n - k] += v;
        }
        let (re, _) = FourierAnalysis::forward(&c, &[]);
        Ok(re)
    }

    /// Biased autocorrelation of the mean-removed signal for lags `0..n`, via zero-padded FFT.
    fn biased_autocorrelation(signal: &[f64]) -> Vec<f64> {
        let n = signal.len();
        let mean = signal.iter().sum::<f64>() / n as f64;
        let m = (2 * n).next_power_of_two();
        let mut x = vec![0.0; m];
        for (slot, &v) in x.iter_mut().zip(signal) {
            *slot = v - mean;
        }
        let (fr, fi) = FourierAnalysis::forward(&x, &[]);
        let power: Vec<f64> = fr.iter().zip(&fi).map(|(a, b)| a * a + b * b).collect();
        let (ac, _) = FourierAnalysis::inverse(&power, &[]);
        ac.into_iter().take(n).map(|v| v / n as f64).collect()
    }
}
