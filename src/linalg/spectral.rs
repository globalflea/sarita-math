// Copyright (c) 2026 the Sarita project authors
//
// spectral.rs — Fourier, InverseFourier, DCT/DST, Periodogram, Spectrogram, and Cepstrum.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::fft::FourierAnalysis;
use super::orthogonal::OrthogonalTransforms;

/// Spectral windowing functions for periodogram and cross-spectral estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpectralWindowKind {
    /// Rectangular (unwindowed / boxcar) window.
    #[serde(rename = "Rectangular")]
    Rectangular,
    /// Hann raised-cosine window.
    #[serde(rename = "Hann")]
    Hann,
    /// Hamming raised-cosine window.
    #[serde(rename = "Hamming")]
    Hamming,
    /// Blackman three-term cosine window.
    #[serde(rename = "Blackman")]
    Blackman,
}

impl SpectralWindowKind {
    /// Returns all window kinds in canonical enumeration order.
    #[must_use]
    pub const fn all() -> [Self; 4] {
        [Self::Rectangular, Self::Hann, Self::Hamming, Self::Blackman]
    }

    /// Computes window weights of length `n`.
    #[must_use]
    pub fn weights(self, n: usize) -> Vec<f64> {
        if n <= 1 {
            return vec![1.0];
        }
        let denom = (n - 1) as f64;
        (0..n)
            .map(|i| {
                let phase = 2.0 * PI * (i as f64) / denom;
                match self {
                    Self::Rectangular => 1.0,
                    Self::Hann => 0.5 * (1.0 - phase.cos()),
                    Self::Hamming => 0.54 - 0.46 * phase.cos(),
                    Self::Blackman => 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos(),
                }
            })
            .collect()
    }
}

/// Complex Discrete Fourier Transform result following Wolfram Mathematica's unitary normalization $1/\sqrt{N}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscreteFourierSpectrum {
    /// Real spectral coefficients.
    pub real: Vec<f64>,
    /// Imaginary spectral coefficients.
    pub imag: Vec<f64>,
    /// Euclidean magnitudes $\sqrt{R_s^2 + I_s^2}$.
    pub magnitude: Vec<f64>,
    /// Phase angles $\operatorname{atan2}(I_s, R_s)$ in radians.
    pub phase_radians: Vec<f64>,
}

impl DiscreteFourierSpectrum {
    /// Creates a new `DiscreteFourierSpectrum`.
    #[must_use]
    pub fn new(
        real: Vec<f64>,
        imag: Vec<f64>,
        magnitude: Vec<f64>,
        phase_radians: Vec<f64>,
    ) -> Self {
        Self {
            real,
            imag,
            magnitude,
            phase_radians,
        }
    }
}

/// Pure mathematical Fourier, DCT/DST, Periodogram, Spectrogram, and Cepstrum algorithms.
#[derive(Debug, Clone, Copy)]
pub struct SpectralSignalProcessing;

impl SpectralSignalProcessing {
    /// Computes the unitary Discrete Fourier Transform (`Fourier[list]` in Mathematica):
    /// $$F_s = \frac{1}{\sqrt{N}} \sum_{r=0}^{N-1} u_r \, e^{2\pi i r s / N}$$
    ///
    /// Computed in $O(N \log N)$ for any $N$ via [`FourierAnalysis`]: for real input
    /// $F_s = \overline{X_s} / \sqrt{N}$ where $X$ is the engineering-convention DFT.
    #[must_use]
    pub fn fourier(signal: &[f64]) -> DiscreteFourierSpectrum {
        let n = signal.len();
        if n == 0 {
            return DiscreteFourierSpectrum::new(vec![], vec![], vec![], vec![]);
        }
        let scale = 1.0 / (n as f64).sqrt();
        let (x_re, x_im) = FourierAnalysis::forward(signal, &[]);
        let re: Vec<f64> = x_re.iter().map(|v| v * scale).collect();
        let im: Vec<f64> = x_im.iter().map(|v| -v * scale).collect();
        let mag = re.iter().zip(&im).map(|(r, i)| r.hypot(*i)).collect();
        let phi = re.iter().zip(&im).map(|(r, i)| i.atan2(*r)).collect();
        DiscreteFourierSpectrum::new(re, im, mag, phi)
    }

    /// Computes the unitary Inverse Discrete Fourier Transform (`InverseFourier` in Mathematica)
    /// from real and optional imaginary spectral components:
    /// $$u_r = \frac{1}{\sqrt{N}} \sum_{s=0}^{N-1} (R_s + i I_s) e^{-2\pi i r s / N}$$
    ///
    /// Returns the real part of the reconstruction. Computed in $O(N \log N)$ via [`FourierAnalysis`].
    #[must_use]
    pub fn inverse_fourier(real: &[f64], imag: Option<&[f64]>) -> Vec<f64> {
        let n = real.len();
        if n == 0 {
            return vec![];
        }
        let scale = 1.0 / (n as f64).sqrt();
        let (out_re, _) = FourierAnalysis::forward(real, imag.unwrap_or(&[]));
        out_re.into_iter().map(|v| v * scale).collect()
    }

    /// Computes `FourierDCT[list, type]` (orthonormal Type-II or Type-III Discrete Cosine Transform).
    /// Type-II (`dct_type == 2`) is the canonical forward transform; Type-III (`dct_type == 3`) is its exact orthonormal inverse.
    /// Any other `dct_type` is treated as Type-II. Delegates to [`OrthogonalTransforms`] ($O(N \log N)$).
    #[must_use]
    pub fn fourier_dct(signal: &[f64], dct_type: i32) -> Vec<f64> {
        if dct_type == 3 {
            OrthogonalTransforms::dct_iii(signal)
        } else {
            OrthogonalTransforms::dct_ii(signal)
        }
    }

    /// Computes `FourierDST[list]` (orthonormal Type-II Discrete Sine Transform), $O(N \log N)$.
    #[must_use]
    pub fn fourier_dst(signal: &[f64]) -> Vec<f64> {
        OrthogonalTransforms::dst_ii(signal)
    }

    /// Zero-lag reflective-boundary smoother using `fourier_dct` (retains low-frequency cosine modes `keep_modes`
    /// and reconstructs via Type-III `fourier_dct`, eliminating FFT boundary jump ringing on trending series).
    #[must_use]
    pub fn dct_zero_lag_smooth(signal: &[f64], keep_modes: usize) -> Vec<f64> {
        if signal.len() < 4 {
            return signal.to_vec();
        }
        let mut coeffs = Self::fourier_dct(signal, 2);
        let cutoff = keep_modes.clamp(1, coeffs.len());
        for c in coeffs.iter_mut().skip(cutoff) {
            *c = 0.0;
        }
        Self::fourier_dct(&coeffs, 3)
    }

    /// Computes `PeriodogramArray[list, window]` (squared magnitude of windowed, mean-centered DFT).
    #[must_use]
    pub fn periodogram_array(signal: &[f64], window: SpectralWindowKind) -> Vec<f64> {
        let n = signal.len();
        if n == 0 {
            return vec![];
        }
        let mean = signal.iter().sum::<f64>() / (n as f64);
        let w = window.weights(n);
        let w_energy = (w.iter().map(|&wi| wi * wi).sum::<f64>() / (n as f64)).max(1e-12);
        let windowed: Vec<f64> = signal
            .iter()
            .zip(w.iter())
            .map(|(&s, &wi)| (s - mean) * wi)
            .collect();
        let spec = Self::fourier(&windowed);
        spec.magnitude
            .into_iter()
            .map(|m| (m * m) / w_energy)
            .collect()
    }

    /// Computes `SpectrogramArray[list, windowLength, hopSize]` (Short-Time Fourier Transform 2D power matrix).
    /// Each row represents the one-sided power spectrum of a sliding time window.
    #[must_use]
    pub fn spectrogram_array(
        signal: &[f64],
        window_length: usize,
        hop_size: usize,
        window: SpectralWindowKind,
    ) -> Vec<Vec<f64>> {
        let n = signal.len();
        if n == 0 {
            return vec![];
        }
        let w_len = window_length.min(n).max(8);
        let step = hop_size.max(1);
        if n < w_len {
            return vec![];
        }

        let mut frames = Vec::new();
        let half_bins = w_len / 2 + 1;
        let mut start = 0;
        while start + w_len <= n {
            let slice = &signal[start..(start + w_len)];
            let full_psd = Self::periodogram_array(slice, window);
            frames.push(full_psd.into_iter().take(half_bins).collect());
            start += step;
        }
        frames
    }

    /// Computes `CepstrumArray[list]` (real power cepstrum $\mathcal{F}^{-1}\{\log(|\mathcal{F}\{x\}|^2 + \epsilon)\}$),
    /// measuring harmonic quefrency spacing (periodic echo families in the spectrum).
    #[must_use]
    pub fn cepstrum_array(signal: &[f64]) -> Vec<f64> {
        let psd = Self::periodogram_array(signal, SpectralWindowKind::Hann);
        if psd.is_empty() {
            return vec![];
        }
        let log_psd: Vec<f64> = psd.into_iter().map(|p| p.max(1e-12).ln()).collect();
        Self::inverse_fourier(&log_psd, None)
    }
}
