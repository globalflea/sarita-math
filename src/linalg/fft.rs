// Copyright (c) 2026 the Sarita project authors
//
// fft.rs
// sarita_math::linalg
//
// O(N log N) complex discrete Fourier transform for arbitrary N: iterative radix-2
// Cooley–Tukey for powers of two, Bluestein's chirp-z algorithm for every other length.

use std::f64::consts::PI;

/// Fast Fourier transforms of arbitrary length in $O(N \log N)$.
///
/// Conventions (engineering / NumPy):
/// - [`forward`](Self::forward): $X_k = \sum_{n=0}^{N-1} x_n \, e^{-2\pi i k n / N}$ (unnormalized).
/// - [`inverse`](Self::inverse): $x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k \, e^{+2\pi i k n / N}$.
///
/// Inputs are given as separate real and imaginary slices. If `imag` is shorter than `real`
/// the missing entries are treated as zero (pass `&[]` for a real signal); the transform length
/// is `real.len()`. Powers of two use iterative radix-2 Cooley–Tukey; all other lengths use
/// Bluestein's chirp-z reformulation as a power-of-two circular convolution.
#[derive(Debug, Clone, Copy)]
pub struct FourierAnalysis;

impl FourierAnalysis {
    /// Forward DFT $X_k = \sum_n x_n e^{-2\pi i k n / N}$. Returns `(real, imag)`.
    #[must_use]
    pub fn forward(real: &[f64], imag: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut re, mut im) = Self::split(real, imag);
        Self::transform(&mut re, &mut im);
        (re, im)
    }

    /// Inverse DFT $x_n = \frac1N \sum_k X_k e^{+2\pi i k n / N}$. Returns `(real, imag)`.
    #[must_use]
    pub fn inverse(real: &[f64], imag: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = real.len();
        let (mut re, mut im) = Self::split(real, imag);
        // inverse(x) = conj(forward(conj(x))) / N
        for v in &mut im {
            *v = -*v;
        }
        Self::transform(&mut re, &mut im);
        let scale = if n == 0 { 0.0 } else { 1.0 / n as f64 };
        for v in &mut re {
            *v *= scale;
        }
        for v in &mut im {
            *v *= -scale;
        }
        (re, im)
    }

    fn split(real: &[f64], imag: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let re = real.to_vec();
        let im = (0..real.len())
            .map(|i| imag.get(i).copied().unwrap_or(0.0))
            .collect();
        (re, im)
    }

    /// In-place forward transform of any length.
    fn transform(re: &mut [f64], im: &mut [f64]) {
        let n = re.len();
        if n <= 1 {
            return;
        }
        if n.is_power_of_two() {
            Self::radix2(re, im);
        } else {
            Self::bluestein(re, im);
        }
    }

    /// Moves every entry to the place whose binary number, written with `log2 n` digits, is its own read backwards.
    /// `n` must be a power of two. The reversal is its own inverse, so each pair is exchanged once.
    fn bit_reversal_permutation(re: &mut [f64], im: &mut [f64]) {
        let n = re.len();
        let unused_bits = usize::BITS - n.ilog2();
        for index in 0..n {
            // A single entry leaves all bits unused, and stays where it is.
            let reversed = index.reverse_bits().checked_shr(unused_bits).unwrap_or(0);
            if index < reversed {
                re.swap(index, reversed);
                im.swap(index, reversed);
            }
        }
    }

    /// Iterative in-place radix-2 decimation-in-time FFT (`n` must be a power of two).
    fn radix2(re: &mut [f64], im: &mut [f64]) {
        let n = re.len();
        Self::bit_reversal_permutation(re, im);
        // Twiddles exp(-2πik/n), each computed directly (no recurrence drift).
        let half = n / 2;
        let (tw_re, tw_im): (Vec<f64>, Vec<f64>) = (0..half)
            .map(|k| {
                let a = -2.0 * PI * (k as f64) / (n as f64);
                (a.cos(), a.sin())
            })
            .unzip();
        let mut len = 2;
        while len <= n {
            let stride = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = (tw_re[k * stride], tw_im[k * stride]);
                    let (a, b) = (start + k, start + k + len / 2);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len <<= 1;
        }
    }

    /// Bluestein chirp-z: $X_k = w_k \sum_n (x_n w_n) \overline{w_{k-n}}$ with $w_k = e^{-i\pi k^2/N}$,
    /// evaluated as a circular convolution of power-of-two length $M \ge 2N - 1$.
    fn bluestein(re: &mut [f64], im: &mut [f64]) {
        let n = re.len();
        let m = (2 * n - 1).next_power_of_two();
        // Chirp w_k = exp(-iπ k²/n); reduce k² mod 2n exactly so the angle stays accurate for large k.
        let two_n = 2 * n as u128;
        let (w_re, w_im): (Vec<f64>, Vec<f64>) = (0..n)
            .map(|k| {
                let k2 = ((k as u128) * (k as u128)) % two_n;
                let a = -PI * (k2 as f64) / (n as f64);
                (a.cos(), a.sin())
            })
            .unzip();

        // a_k = x_k * w_k, zero-padded to m.
        let (mut a_re, mut a_im) = (vec![0.0; m], vec![0.0; m]);
        for k in 0..n {
            a_re[k] = re[k] * w_re[k] - im[k] * w_im[k];
            a_im[k] = re[k] * w_im[k] + im[k] * w_re[k];
        }
        // b = conj(w) placed symmetrically: b_0..b_{n-1} and b_{m-k} = conj(w_k).
        let (mut b_re, mut b_im) = (vec![0.0; m], vec![0.0; m]);
        b_re[0] = w_re[0];
        b_im[0] = -w_im[0];
        for k in 1..n {
            b_re[k] = w_re[k];
            b_im[k] = -w_im[k];
            b_re[m - k] = w_re[k];
            b_im[m - k] = -w_im[k];
        }

        Self::radix2(&mut a_re, &mut a_im);
        Self::radix2(&mut b_re, &mut b_im);
        for i in 0..m {
            let (ar, ai, br, bi) = (a_re[i], a_im[i], b_re[i], b_im[i]);
            a_re[i] = ar * br - ai * bi;
            // Pre-conjugate for the inverse-via-forward trick below.
            a_im[i] = -(ar * bi + ai * br);
        }
        Self::radix2(&mut a_re, &mut a_im);
        let inv_m = 1.0 / m as f64;
        for k in 0..n {
            // conv_k = conj(forward(conj(A·B)))_k / m
            let (cr, ci) = (a_re[k] * inv_m, -a_im[k] * inv_m);
            re[k] = cr * w_re[k] - ci * w_im[k];
            im[k] = cr * w_im[k] + ci * w_re[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// By the definition: digit `d` of the old place, counted from the right, is digit `d` of the new one from the left.
    #[test]
    fn bit_reversal_permutation_follows_its_definition() {
        for digits in [0, 1, 3, 10] {
            let n = 1usize << digits;
            let mut re: Vec<f64> = (0..n).map(|place| place as f64).collect();
            let mut im: Vec<f64> = re.iter().map(|value| -value).collect();
            FourierAnalysis::bit_reversal_permutation(&mut re, &mut im);
            for old_place in 0..n {
                let new_place: usize = (0..digits)
                    .map(|d| (old_place / 2usize.pow(d) % 2) * 2usize.pow(digits - 1 - d))
                    .sum();
                assert_eq!(
                    re[new_place], old_place as f64,
                    "size {n}, place {old_place}"
                );
                assert_eq!(
                    im[new_place],
                    -(old_place as f64),
                    "size {n}, place {old_place}"
                );
            }
        }
    }
}
