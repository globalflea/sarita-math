// Copyright (c) 2026 the Sarita project authors
//
// lib.rs
// sarita_math
//
//! Pure Rust scientific computing, linear algebra, probability distributions,
//! automatic differentiation, numerical quadrature, spline interpolation,
//! continuous optimization, and quantitative finance library for the Sarita crates.

#![deny(unsafe_code)]
#![warn(missing_docs)]

/// Automatic differentiation (`DualNumber`), central finite differences, and adaptive Gauss–Kronrod quadrature.
pub mod calculus;
/// Continuous probability distributions (`Normal`, `StudentsT`, `Weibull`, `Exponential`, `Uniform`) and special functions.
pub mod distributions;
/// Monotonic PCHIP (`CubicHermiteSpline`) and non-oscillatory `AkimaSpline` interpolation.
pub mod interpolation;
/// Dense vectors, matrices, decompositions (`LU`, `Cholesky`, `QR`, `SVD`, `Eigen`), regression, PCA, spectral transforms, and set-theoretic DAG algebra.
pub mod linalg;
/// Continuous multivariate optimization solvers (`LBFGSSolver`, `NelderMeadSolver`, `StrongWolfeLineSearch`, `LineSearch`).
pub mod optimize;
/// Quantitative finance pricing (`BlackScholes`, `ImpliedVolatility`, `YieldCurve`, `FixedRateBond`, `DayCounter`, `MarketCalendar`).
pub mod quant;
/// Signal processing transforms (`MODWT`, `WaveletFilter`, `modwt`, `imodwt`).
pub mod signal;
/// Statistical sampling (`WeightedSampler`) and `sarita-core` stochastic primitives.
pub mod stats;

pub use calculus::{CalculusError, DualNumber, FiniteDifference, GaussKronrodQuadrature};
pub use distributions::{
    ContinuousDistribution, DistributionError, ExponentialDistribution, NormalDistribution,
    StudentsTDistribution, UniformDistribution, WeibullDistribution, WeightedSampler,
};
pub use interpolation::{AkimaSpline, CubicHermiteSpline, InterpolationError};
pub use linalg::{
    AutoregressiveSpectrumResult, CholeskyDecomposition, CrossSpectralLeadLagResult,
    DiscreteFourierSpectrum, EigenResult, FourierAnalysis, HaarWaveletDecomposition,
    HilbertAnalyticResult, LUDecomposition, LinearAlgebraError, MathError, Matrix, OLSResult,
    OrthogonalTransforms, PCAResult, Periodogram, QRDecomposition, SVDResult, SetOperation,
    SetPipelineDAGEngine, SetPipelineEdge, SetPipelineEvaluation, SetPipelineStage,
    SetStageTelemetry, SetTheory, SingularSpectrumDecomposition, SpectralDistanceMethod,
    SpectralSignalProcessing, SpectralWindowKind, Vector, cond, eigh_symmetric, ols_fit, pca_fit,
    pinv, rank, svd,
};
pub use optimize::{
    LBFGSSolver, LineSearch, NelderMeadSolver, OptimizationError, OptimizationResult,
    StrongWolfeLineSearch, WolfeStep,
};
pub use quant::{
    BlackScholes, BusinessDayConvention, CalendarDate, DayCounter, DayCounterConvention,
    FixedRateBond, ImpliedVolatility, MarketCalendar, MarketCalendarType, OptionGreeks, OptionType,
    SaritaMathQuant, YieldCurve,
};
pub use signal::{MODWT, WaveletFilter, imodwt, imodwt_with_filter, modwt, modwt_with_filter};
