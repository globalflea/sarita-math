// Copyright (c) 2026 the Sarita project authors

use std::ops::{Add, Index, IndexMut, Mul, Sub};

use serde::{Deserialize, Serialize};

use super::vector::Vector;

/// High-performance 2D dense numerical matrix stored in row-major order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Matrix {
    /// The number of rows in the matrix.
    pub rows: usize,
    /// The number of columns in the matrix.
    pub columns: usize,
    /// Flat row-major contiguous storage buffer.
    pub(crate) storage: Vec<f64>,
}

impl Matrix {
    /// Initializes a matrix of dimensions $R \times C$ filled with flat row-major data.
    pub fn new(rows: usize, columns: usize, data: impl Into<Vec<f64>>) -> Self {
        let storage = data.into();
        assert_eq!(
            storage.len(),
            rows * columns,
            "Data count must equal rows * columns"
        );
        Self {
            rows,
            columns,
            storage,
        }
    }

    /// Initializes a matrix of dimensions $R \times C$ filled with a repeated scalar value.
    pub fn from_elem(rows: usize, columns: usize, value: f64) -> Self {
        Self {
            rows,
            columns,
            storage: vec![value; rows * columns],
        }
    }

    /// Creates an identity matrix of size $N \times N$.
    pub fn identity(size: usize) -> Self {
        let mut mat = Self::from_elem(size, size, 0.0);
        for i in 0..size {
            mat[(i, i)] = 1.0;
        }
        mat
    }

    /// Creates a matrix of zeros of dimensions $R \times C$.
    pub fn zeros(rows: usize, columns: usize) -> Self {
        Self::from_elem(rows, columns, 0.0)
    }

    /// Total number of scalar elements in the matrix ($R \times C$).
    pub fn count(&self) -> usize {
        self.rows * self.columns
    }

    /// Indicates whether the matrix is square ($R = C$).
    pub fn is_square(&self) -> bool {
        self.rows == self.columns
    }

    /// Returns a slice of the underlying row-major storage.
    pub fn as_slice(&self) -> &[f64] {
        &self.storage
    }

    /// Extracts a row as a `Vector`.
    pub fn row(&self, index: usize) -> Vector {
        assert!(index < self.rows, "Row index out of bounds");
        let start = index * self.columns;
        Vector::from(&self.storage[start..(start + self.columns)])
    }

    /// Extracts a column as a `Vector`.
    pub fn column(&self, index: usize) -> Vector {
        assert!(index < self.columns, "Column index out of bounds");
        let mut col = vec![0.0; self.rows];
        for r in 0..self.rows {
            col[r] = self.storage[r * self.columns + index];
        }
        Vector::new(col)
    }

    /// Computes the transpose of the matrix ($A^T$).
    pub fn transposed(&self) -> Self {
        if self.rows == 0 || self.columns == 0 {
            return Self::zeros(self.columns, self.rows);
        }
        let mut result = vec![0.0; self.count()];
        for r in 0..self.rows {
            for c in 0..self.columns {
                result[c * self.rows + r] = self.storage[r * self.columns + c];
            }
        }
        Self::new(self.columns, self.rows, result)
    }

    /// Multiplies the matrix by a scalar value.
    pub fn scaled(&self, factor: f64) -> Self {
        Self {
            rows: self.rows,
            columns: self.columns,
            storage: self.storage.iter().map(|x| x * factor).collect(),
        }
    }

    /// Multiplies this matrix by another matrix ($A \times B$).
    pub fn matmul(&self, rhs: &Self) -> Self {
        assert_eq!(
            self.columns, rhs.rows,
            "Matrix dimensions mismatch for multiplication"
        );
        let m = self.rows;
        let k = self.columns;
        let n = rhs.columns;
        if m == 0 || k == 0 || n == 0 {
            return Self::zeros(m, n);
        }
        let mut result = vec![0.0; m * n];
        for i in 0..m {
            for p in 0..k {
                let a_ip = self.storage[i * k + p];
                let rhs_row = &rhs.storage[(p * n)..((p + 1) * n)];
                let out_row = &mut result[(i * n)..((i + 1) * n)];
                for j in 0..n {
                    out_row[j] += a_ip * rhs_row[j];
                }
            }
        }
        Self::new(m, n, result)
    }

    /// Multiplies this matrix by a column vector ($A x$).
    pub fn mul_vec(&self, vec: &Vector) -> Vector {
        assert_eq!(
            self.columns,
            vec.count(),
            "Matrix columns must match vector count"
        );
        let m = self.rows;
        let n = self.columns;
        if m == 0 || n == 0 {
            return Vector::zeros(m);
        }
        let mut result = vec![0.0; m];
        for i in 0..m {
            let row_slice = &self.storage[(i * n)..((i + 1) * n)];
            let mut sum = 0.0;
            for j in 0..n {
                sum += row_slice[j] * vec[j];
            }
            result[i] = sum;
        }
        Vector::new(result)
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;

    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.rows && col < self.columns,
            "Matrix index out of bounds"
        );
        &self.storage[row * self.columns + col]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        assert!(
            row < self.rows && col < self.columns,
            "Matrix index out of bounds"
        );
        &mut self.storage[row * self.columns + col]
    }
}

impl Mul for Matrix {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        self.matmul(&rhs)
    }
}

impl Mul for &Matrix {
    type Output = Matrix;

    fn mul(self, rhs: Self) -> Self::Output {
        self.matmul(rhs)
    }
}

impl Mul<Vector> for Matrix {
    type Output = Vector;

    fn mul(self, rhs: Vector) -> Self::Output {
        self.mul_vec(&rhs)
    }
}

impl Mul<&Vector> for &Matrix {
    type Output = Vector;

    fn mul(self, rhs: &Vector) -> Self::Output {
        self.mul_vec(rhs)
    }
}

impl Add for Matrix {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

impl Add for &Matrix {
    type Output = Matrix;

    fn add(self, rhs: Self) -> Self::Output {
        assert!(
            self.rows == rhs.rows && self.columns == rhs.columns,
            "Matrix dimensions must match"
        );
        let data: Vec<f64> = self
            .storage
            .iter()
            .zip(rhs.storage.iter())
            .map(|(a, b)| a + b)
            .collect();
        Matrix::new(self.rows, self.columns, data)
    }
}

impl Sub for Matrix {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

impl Sub for &Matrix {
    type Output = Matrix;

    fn sub(self, rhs: Self) -> Self::Output {
        assert!(
            self.rows == rhs.rows && self.columns == rhs.columns,
            "Matrix dimensions must match"
        );
        let data: Vec<f64> = self
            .storage
            .iter()
            .zip(rhs.storage.iter())
            .map(|(a, b)| a - b)
            .collect();
        Matrix::new(self.rows, self.columns, data)
    }
}
