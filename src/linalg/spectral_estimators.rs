// Copyright (c) 2026 the Sarita project authors
//
// spectral_estimators.rs — Hilbert analytic signal, Burg MEM spectrum, and cross-spectral coherence.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::fft::FourierAnalysis;
use super::spectral::{SpectralSignalProcessing, SpectralWindowKind};

/// Instantaneous envelope, phase, and cycle period derived from the discrete Hilbert Analytic Signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HilbertAnalyticResult {
    /// Hilbert quadrature component $\mathcal{H}\{x\}(t)$.
    pub quadrature: Vec<f64>,
    /// Instantaneous amplitude envelope $\sqrt{x(t)^2 + \mathcal{H}\{x\}(t)^2}$.
    pub instantaneous_envelope: Vec<f64>,
    /// Instantaneous phase in degrees $[-180^\circ, 180^\circ]$.
    pub instantaneous_phase_degrees: Vec<f64>,
    /// Smoothed instantaneous cycle period in bars $[4, 64]$.
    pub instantaneous_period_bars: Vec<f64>,
}

/// All-pole Burg Maximum Entropy Method (MEM) autoregressive spectral estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoregressiveSpectrumResult {
    /// Evaluated cycle periods in bars.
    pub periods_bars: Vec<f64>,
    /// Normalized all-pole power spectral density in $[0, 1]$.
    pub normalized_power: Vec<f64>,
    /// Period (in bars) with maximum spectral power.
    pub dominant_period_bars: f64,
    /// Fitted autoregressive coefficients $a_1 \dots a_p$.
    pub ar_coefficients: Vec<f64>,
}

/// Cross-spectral coherence and phase lead/lag profile between two series across cycle periods.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossSpectralLeadLagResult {
    /// Cycle periods in bars $[4, 64]$.
    pub periods_bars: Vec<f64>,
    /// Magnitude-squared coherence $C_{xy}(T) \in [0, 1]$.
    pub coherence: Vec<f64>,
    /// Cross-phase angle $\theta(T)$ in radians.
    pub phase_difference_radians: Vec<f64>,
    /// Phase lead/lag converted to bars $\frac{\theta(T)}{2\pi} T$.
    pub lead_lag_bars: Vec<f64>,
    /// Dominant shared cycle period maximizing joint coherent power.
    pub dominant_shared_period_bars: f64,
    /// Coherence at `dominant_shared_period_bars`.
    pub coherence_at_dominant_period: f64,
    /// Lead/lag (in bars) at `dominant_shared_period_bars`.
    pub lead_lag_bars_at_dominant_period: f64,
}

impl SpectralSignalProcessing {
    /// Computes the discrete Analytic Signal $z(t) = x(t) + i\,\mathcal{H}\{x\}(t)$ via FFT frequency-domain quadrature filtering.
    #[must_use]
    pub fn hilbert_transform(signal: &[f64]) -> HilbertAnalyticResult {
        let n = signal.len();
        if n < 4 {
            return HilbertAnalyticResult {
                quadrature: vec![0.0; n],
                instantaneous_envelope: signal.iter().map(|v| v.abs()).collect(),
                instantaneous_phase_degrees: vec![0.0; n],
                instantaneous_period_bars: vec![20.0; n],
            };
        }
        let detrended = Self::linear_detrend(signal);
        let dft = Self::fourier(&detrended);
        let (mut h_re, mut h_im) = (vec![0.0; n], vec![0.0; n]);
        h_re[0] = dft.real[0];
        h_im[0] = dft.imag[0];
        // Double the strictly-positive bins 1..ceil(n/2); keep DC and (for even n) Nyquist once.
        let half = n / 2;
        for k in 1..n.div_ceil(2) {
            h_re[k] = 2.0 * dft.real[k];
            h_im[k] = 2.0 * dft.imag[k];
        }
        if n % 2 == 0 {
            h_re[half] = dft.real[half];
            h_im[half] = dft.imag[half];
        }

        // sum_t = Σ_k H_k e^{-2πi t k / n} (one O(n log n) transform for all t).
        let scale = 1.0 / (n as f64).sqrt();
        let (_, sum_im) = FourierAnalysis::forward(&h_re, &h_im);
        let (mut quad, mut env, mut phase_deg, mut phase_rad) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);

        for t in 0..n {
            // With the e^{+i} forward convention the one-sided spectrum above yields the
            // conjugate analytic signal, so its imaginary part is -H{x}; negate to store H{x}.
            let (q_val, r_val) = (-sum_im[t] * scale, detrended[t]);
            quad[t] = q_val;
            env[t] = r_val.hypot(q_val);
            let phi = q_val.atan2(r_val);
            phase_rad[t] = phi;
            phase_deg[t] = phi * 180.0 / PI;
        }

        let mut inst_period = vec![20.0; n];
        for t in 1..n {
            let mut d_phi = phase_rad[t] - phase_rad[t - 1];
            while d_phi <= -PI {
                d_phi += 2.0 * PI;
            }
            while d_phi > PI {
                d_phi -= 2.0 * PI;
            }
            let raw_p = (2.0 * PI) / d_phi.abs().clamp(2.0 * PI / 64.0, 2.0 * PI / 4.0);
            inst_period[t] = if t == 1 {
                raw_p
            } else {
                0.35 * raw_p + 0.65 * inst_period[t - 1]
            };
        }
        if n > 1 {
            inst_period[0] = inst_period[1];
        }
        HilbertAnalyticResult {
            quadrature: quad,
            instantaneous_envelope: env,
            instantaneous_phase_degrees: phase_deg,
            instantaneous_period_bars: inst_period,
        }
    }

    /// Computes Burg's Maximum Entropy Method (`AutoregressiveSpectrum[list, order]`) all-pole PSD across periods $T \in [4, \min(64, N)]$.
    #[must_use]
    pub fn autoregressive_spectrum(
        signal: &[f64],
        order: usize,
        min_period_bars: f64,
        max_period_bars: f64,
        num_bins: usize,
    ) -> AutoregressiveSpectrumResult {
        let n = signal.len();
        let p = order.min((n / 2).saturating_sub(1)).max(2);
        if n < 8 || p < 2 {
            return AutoregressiveSpectrumResult {
                periods_bars: vec![],
                normalized_power: vec![],
                dominant_period_bars: 20.0,
                ar_coefficients: vec![],
            };
        }
        let x = Self::linear_detrend(signal);
        let (mut ef, mut eb, mut a) = (x.clone(), x.clone(), vec![0.0; p + 1]);
        a[0] = 1.0;
        let mut sigma2 = x.iter().map(|&v| v * v).sum::<f64>() / (n as f64);

        for m in 1..=p {
            let (mut num, mut den) = (0.0, 0.0);
            for t in m..n {
                num += ef[t] * eb[t - 1];
                den += ef[t] * ef[t] + eb[t - 1] * eb[t - 1];
            }
            let k = if den > 1e-14 { -2.0 * num / den } else { 0.0 };
            let mut a_next = a.clone();
            for i in 1..m {
                a_next[i] = a[i] + k * a[m - i];
            }
            a_next[m] = k;
            a = a_next;
            sigma2 *= (1.0 - k * k).max(1e-12);
            for t in (m..n).rev() {
                let (f_old, b_old) = (ef[t], eb[t - 1]);
                ef[t] = f_old + k * b_old;
                eb[t] = b_old + k * f_old;
            }
        }

        let upper_p = max_period_bars.min(n as f64).max(min_period_bars + 2.0);
        let bins = num_bins.max(8);
        let (mut periods, mut power) = (Vec::with_capacity(bins), Vec::with_capacity(bins));
        let (mut best_period, mut max_pwr) = (20.0, -1.0);

        for b in 0..bins {
            let t_bars =
                min_period_bars + (upper_p - min_period_bars) * (b as f64) / ((bins - 1) as f64);
            let omega = 2.0 * PI / t_bars;
            let (mut re, mut im) = (1.0, 0.0);
            for (m, &a_m) in a.iter().enumerate().skip(1) {
                re += a_m * (omega * (m as f64)).cos();
                im -= a_m * (omega * (m as f64)).sin();
            }
            let psd = sigma2 / (re * re + im * im).max(1e-12);
            periods.push(t_bars);
            power.push(psd);
            if psd > max_pwr {
                max_pwr = psd;
                best_period = t_bars;
            }
        }
        let norm_factor = max_pwr.max(1e-12);
        AutoregressiveSpectrumResult {
            periods_bars: periods,
            normalized_power: power.into_iter().map(|p_val| p_val / norm_factor).collect(),
            dominant_period_bars: best_period,
            ar_coefficients: a.into_iter().skip(1).collect(),
        }
    }

    /// Computes frequency-smoothed Cross-Spectral Coherence $C_{xy}(T) \in [0, 1]$ and Phase Lead/Lag $\Delta \tau(T)$ (in bars).
    ///
    /// Uses a single Hann-windowed segment with a 3-bin (1/4, 1/2, 1/4) Daniell-style smoother across
    /// frequency, not Welch segment averaging.
    #[must_use]
    pub fn cross_spectral_lead_lag(
        series_a: &[f64],
        series_b: &[f64],
    ) -> Option<CrossSpectralLeadLagResult> {
        let n = series_a.len().min(series_b.len());
        if n < 16 {
            return None;
        }
        let a = Self::linear_detrend(&series_a[series_a.len() - n..]);
        let b = Self::linear_detrend(&series_b[series_b.len() - n..]);
        let w = SpectralWindowKind::Hann.weights(n);
        let win_a: Vec<f64> = a.iter().zip(w.iter()).map(|(&ai, &wi)| ai * wi).collect();
        let win_b: Vec<f64> = b.iter().zip(w.iter()).map(|(&bi, &wi)| bi * wi).collect();
        let (dft_a, dft_b) = (Self::fourier(&win_a), Self::fourier(&win_b));

        let half = n / 2;
        let (mut raw_pxx, mut raw_pyy) = (vec![0.0; half + 1], vec![0.0; half + 1]);
        let (mut raw_cxy_re, mut raw_cxy_im) = (vec![0.0; half + 1], vec![0.0; half + 1]);
        for k in 1..=half {
            let (ar, ai, br, bi) = (dft_a.real[k], dft_a.imag[k], dft_b.real[k], dft_b.imag[k]);
            raw_pxx[k] = ar * ar + ai * ai;
            raw_pyy[k] = br * br + bi * bi;
            raw_cxy_re[k] = ar * br + ai * bi;
            raw_cxy_im[k] = ar * bi - ai * br;
        }

        let (mut periods, mut coh, mut phase_diff, mut lead_lag) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut best_joint_power, mut dom_period, mut dom_coh, mut dom_lead_lag) =
            (-1.0, 20.0, 0.0, 0.0);

        for k in 1..half {
            let period = (n as f64) / (k as f64);
            if !(4.0..=64.0).contains(&period) {
                continue;
            }
            let (k_prev, k_next) = ((k - 1).max(1), (k + 1).min(half));
            let sxx = 0.25 * raw_pxx[k_prev] + 0.50 * raw_pxx[k] + 0.25 * raw_pxx[k_next];
            let syy = 0.25 * raw_pyy[k_prev] + 0.50 * raw_pyy[k] + 0.25 * raw_pyy[k_next];
            let s_re = 0.25 * raw_cxy_re[k_prev] + 0.50 * raw_cxy_re[k] + 0.25 * raw_cxy_re[k_next];
            let s_im = 0.25 * raw_cxy_im[k_prev] + 0.50 * raw_cxy_im[k] + 0.25 * raw_cxy_im[k_next];

            let c_val = ((s_re * s_re + s_im * s_im) / (sxx * syy).max(1e-14)).clamp(0.0, 1.0);
            let theta = s_im.atan2(s_re);
            let lag_bars = (theta / (2.0 * PI)) * period;
            periods.push(period);
            coh.push(c_val);
            phase_diff.push(theta);
            lead_lag.push(lag_bars);

            let joint_score = (sxx * syy).sqrt() * c_val;
            if joint_score > best_joint_power {
                (best_joint_power, dom_period, dom_coh, dom_lead_lag) =
                    (joint_score, period, c_val, lag_bars);
            }
        }

        (!periods.is_empty()).then_some(CrossSpectralLeadLagResult {
            periods_bars: periods,
            coherence: coh,
            phase_difference_radians: phase_diff,
            lead_lag_bars: lead_lag,
            dominant_shared_period_bars: dom_period,
            coherence_at_dominant_period: dom_coh,
            lead_lag_bars_at_dominant_period: dom_lead_lag,
        })
    }

    pub(crate) fn linear_detrend(y: &[f64]) -> Vec<f64> {
        let n = y.len();
        if n < 2 {
            return y.to_vec();
        }
        let (mean_x, mean_y) = (((n - 1) as f64) * 0.5, y.iter().sum::<f64>() / (n as f64));
        let (mut num, mut den) = (0.0, 0.0);
        for (i, &yi) in y.iter().enumerate() {
            let dx = (i as f64) - mean_x;
            num += dx * (yi - mean_y);
            den += dx * dx;
        }
        let slope = if den > 1e-12 { num / den } else { 0.0 };
        let intercept = mean_y - slope * mean_x;
        y.iter()
            .enumerate()
            .map(|(i, &yi)| yi - (intercept + slope * (i as f64)))
            .collect()
    }
}
