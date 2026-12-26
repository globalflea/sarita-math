// Copyright (c) 2026 the Sarita project authors

//! Dense linear algebra, matrix decompositions, spectral signal processing, and set-theoretic algebra.

/// Cholesky decomposition ($A = L L^T$) for symmetric positive-definite matrices.
pub mod cholesky;
/// Symmetric eigendecomposition ($A = V \operatorname{diag}(\lambda) V^T$) via cyclic Jacobi sweeps.
pub mod eigen;
/// Strongly typed linear algebra errors.
pub mod error;
/// Arbitrary-length $O(N \log N)$ FFT (radix-2 Cooley–Tukey and Bluestein chirp-z).
pub mod fft;
/// LU decomposition with partial pivoting ($P A = L U$).
pub mod lu;
/// Dense 2D row-major matrix.
pub mod matrix;
/// Orthonormal DCT-II/III, DST-II, and the multi-level Haar discrete wavelet transform.
pub mod orthogonal;
/// Principal Component Analysis (`PCAResult`, `pca_fit`).
pub mod pca;
/// Bartlett, Welch, and Blackman–Tukey power spectral density estimators.
pub mod periodogram;
/// QR decomposition ($A = Q R$) via Modified Gram–Schmidt.
pub mod qr;
/// Ordinary Least Squares (`OLSResult`, `ols_fit`) and Principal Component Analysis (`PCAResult`, `pca_fit`).
pub mod regression;
/// Canonical set-theoretic operations and similarity coefficients.
pub mod set_algebra;
/// Directed acyclic graph (DAG) evaluator for set-theoretic pipelines.
pub mod set_pipeline_dag;
/// Fourier, InverseFourier, DCT/DST, Periodogram, Spectrogram, and Cepstrum transforms.
pub mod spectral;
/// Spectral distance metrics and Singular Spectrum Analysis (SSA).
pub mod spectral_distance_ssa;
/// Hilbert analytic signal, Burg autoregressive MEM spectrum, and cross-spectral coherence.
pub mod spectral_estimators;
/// Thin Singular Value Decomposition (`SVDResult`, `svd`), `rank`, `cond`, and Moore–Penrose `pinv`.
pub mod svd;
/// Contiguous 1D numerical vector.
pub mod vector;

pub use cholesky::CholeskyDecomposition;
pub use eigen::{EigenResult, eigh_symmetric};
pub use error::{LinearAlgebraError, MathError};
pub use fft::FourierAnalysis;
pub use lu::LUDecomposition;
pub use matrix::Matrix;
pub use orthogonal::{HaarWaveletDecomposition, OrthogonalTransforms};
pub use pca::{PCAResult, pca_fit};
pub use periodogram::Periodogram;
pub use qr::QRDecomposition;
pub use regression::{OLSResult, ols_fit};
pub use set_algebra::{SetOperation, SetTheory};
pub use set_pipeline_dag::{
    SetPipelineDAGEngine, SetPipelineEdge, SetPipelineEvaluation, SetPipelineStage,
    SetStageTelemetry,
};
pub use spectral::{DiscreteFourierSpectrum, SpectralSignalProcessing, SpectralWindowKind};
pub use spectral_distance_ssa::{SingularSpectrumDecomposition, SpectralDistanceMethod};
pub use spectral_estimators::{
    AutoregressiveSpectrumResult, CrossSpectralLeadLagResult, HilbertAnalyticResult,
};
pub use svd::{SVDResult, cond, pinv, rank, svd};
pub use vector::Vector;
