// Copyright (c) 2026 the Sarita project authors

use std::ops::{Add, Div, Index, IndexMut, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

/// High-performance 1D contiguous numerical vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Vector {
    pub(crate) storage: Vec<f64>,
}

impl Vector {
    /// Initializes a vector with contiguous slice or vector data.
    pub fn new(elements: impl Into<Vec<f64>>) -> Self {
        Self {
            storage: elements.into(),
        }
    }

    /// Initializes a vector of given size filled with a repeated scalar value.
    pub fn from_elem(value: f64, count: usize) -> Self {
        Self {
            storage: vec![value; count],
        }
    }

    /// Creates a zero vector of given dimension.
    pub fn zeros(count: usize) -> Self {
        Self::from_elem(0.0, count)
    }

    /// The number of scalar elements in the vector.
    pub fn count(&self) -> usize {
        self.storage.len()
    }

    /// Alias for `count()` following Rust collection conventions.
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    /// Indicates whether the vector contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    /// Returns a slice view of the underlying contiguous storage.
    pub fn as_slice(&self) -> &[f64] {
        &self.storage
    }

    /// Returns a cloned `Vec<f64>` of the underlying elements.
    pub fn to_vec(&self) -> Vec<f64> {
        self.storage.clone()
    }

    /// Computes the vector dot product ($x \cdot y$).
    pub fn dot(&self, other: &Self) -> f64 {
        assert_eq!(
            self.count(),
            other.count(),
            "Vector dimensions must match for dot product"
        );
        self.storage
            .iter()
            .zip(other.storage.iter())
            .map(|(a, b)| a * b)
            .sum()
    }

    /// Computes the Euclidean norm ($L_2$ norm) of the vector.
    pub fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }

    /// Multiplies the vector by a scalar value.
    pub fn scaled(&self, factor: f64) -> Self {
        Self {
            storage: self.storage.iter().map(|x| x * factor).collect(),
        }
    }
}

impl From<Vec<f64>> for Vector {
    fn from(storage: Vec<f64>) -> Self {
        Self { storage }
    }
}

impl From<&[f64]> for Vector {
    fn from(slice: &[f64]) -> Self {
        Self {
            storage: slice.to_vec(),
        }
    }
}

impl Index<usize> for Vector {
    type Output = f64;

    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.storage.len(), "Vector index out of bounds");
        &self.storage[index]
    }
}

impl IndexMut<usize> for Vector {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < self.storage.len(), "Vector index out of bounds");
        &mut self.storage[index]
    }
}

impl Add for Vector {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

impl Add for &Vector {
    type Output = Vector;

    fn add(self, rhs: Self) -> Self::Output {
        assert_eq!(
            self.count(),
            rhs.count(),
            "Vector counts must match for addition"
        );
        Vector {
            storage: self
                .storage
                .iter()
                .zip(rhs.storage.iter())
                .map(|(a, b)| a + b)
                .collect(),
        }
    }
}

impl Sub for Vector {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

impl Sub for &Vector {
    type Output = Vector;

    fn sub(self, rhs: Self) -> Self::Output {
        assert_eq!(
            self.count(),
            rhs.count(),
            "Vector counts must match for subtraction"
        );
        Vector {
            storage: self
                .storage
                .iter()
                .zip(rhs.storage.iter())
                .map(|(a, b)| a - b)
                .collect(),
        }
    }
}

impl Neg for Vector {
    type Output = Self;

    fn neg(self) -> Self::Output {
        self.scaled(-1.0)
    }
}

impl Neg for &Vector {
    type Output = Vector;

    fn neg(self) -> Self::Output {
        self.scaled(-1.0)
    }
}

impl Mul<f64> for Vector {
    type Output = Self;

    fn mul(self, scalar: f64) -> Self::Output {
        self.scaled(scalar)
    }
}

impl Mul<f64> for &Vector {
    type Output = Vector;

    fn mul(self, scalar: f64) -> Self::Output {
        self.scaled(scalar)
    }
}

impl Mul<Vector> for f64 {
    type Output = Vector;

    fn mul(self, vec: Vector) -> Self::Output {
        vec.scaled(self)
    }
}

impl Mul<&Vector> for f64 {
    type Output = Vector;

    fn mul(self, vec: &Vector) -> Self::Output {
        vec.scaled(self)
    }
}

impl Div<f64> for Vector {
    type Output = Self;

    fn div(self, scalar: f64) -> Self::Output {
        assert!(scalar != 0.0, "Division by zero in Vector scaling");
        self.scaled(1.0 / scalar)
    }
}

impl Div<f64> for &Vector {
    type Output = Vector;

    fn div(self, scalar: f64) -> Self::Output {
        assert!(scalar != 0.0, "Division by zero in Vector scaling");
        self.scaled(1.0 / scalar)
    }
}
