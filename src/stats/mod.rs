// Copyright (c) 2026 the Sarita project authors

//! Statistical sampling and summary utilities backed by `sarita-core`.

/// Weighted discrete index sampling (`WeightedSampler`).
pub mod sampling;

pub use sampling::WeightedSampler;
pub use sarita_core::algorithms::{Distribution, VectorMath, Xoshiro256StarStar};
