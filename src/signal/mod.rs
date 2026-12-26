// Copyright (c) 2026 the Sarita project authors

//! Signal processing transforms: Maximal Overlap Discrete Wavelet Transform (`MODWT`) and spectral tools.

/// Maximal Overlap Discrete Wavelet Transform (`MODWT`) with Haar and Daubechies `db4` filters.
pub mod wavelet;

pub use wavelet::{MODWT, WaveletFilter, imodwt, imodwt_with_filter, modwt, modwt_with_filter};
