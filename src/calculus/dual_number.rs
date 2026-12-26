// Copyright (c) 2026 the Sarita project authors
//
// dual_number.rs
// sarita_math::calculus
//
// Dual number (a + b*epsilon where epsilon^2 = 0) for exact forward-mode
// automatic differentiation without truncation error.

use std::ops::{Add, Div, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

/// Dual number ($a + b\epsilon$ where $\epsilon^2 = 0$) for exact forward-mode automatic differentiation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DualNumber {
    /// Real primal value ($a$).
    pub real: f64,
    /// Dual / first-derivative tangent value ($b$).
    pub dual: f64,
}

impl DualNumber {
    /// Creates a new `DualNumber` with `real` and `dual` components.
    #[must_use]
    pub const fn new(real: f64, dual: f64) -> Self {
        Self { real, dual }
    }

    /// Creates a constant dual number ($c + 0\epsilon$).
    #[must_use]
    pub const fn constant(real: f64) -> Self {
        Self { real, dual: 0.0 }
    }

    /// Creates an independent variable for differentiation at $x$ ($x + 1\epsilon$).
    #[must_use]
    pub const fn variable(x: f64) -> Self {
        Self { real: x, dual: 1.0 }
    }

    /// Computes the sine of a dual number ($\sin(a) + b\cos(a)\epsilon$).
    #[must_use]
    pub fn sin(self) -> Self {
        Self::new(self.real.sin(), self.dual * self.real.cos())
    }

    /// Computes the cosine of a dual number ($\cos(a) - b\sin(a)\epsilon$).
    #[must_use]
    pub fn cos(self) -> Self {
        Self::new(self.real.cos(), -self.dual * self.real.sin())
    }

    /// Computes the exponential of a dual number ($\exp(a) + b\exp(a)\epsilon$).
    #[must_use]
    pub fn exp(self) -> Self {
        let e = self.real.exp();
        Self::new(e, self.dual * e)
    }

    /// Computes the natural logarithm ($\ln(a) + (b/a)\epsilon$).
    ///
    /// # Panics
    /// Panics if `self.real <= 0.0`.
    #[must_use]
    pub fn log(self) -> Self {
        assert!(
            self.real > 0.0,
            "Natural logarithm undefined for non-positive dual real"
        );
        Self::new(self.real.ln(), self.dual / self.real)
    }

    /// Computes the square root ($\sqrt{a} + (b / (2\sqrt{a}))\epsilon$).
    ///
    /// # Panics
    /// Panics if `self.real <= 0.0`.
    #[must_use]
    pub fn sqrt(self) -> Self {
        assert!(
            self.real > 0.0,
            "Square root undefined for non-positive dual real"
        );
        let root = self.real.sqrt();
        Self::new(root, self.dual / (2.0 * root))
    }

    /// Computes power $x^p$ ($a^p + p b a^{p-1}\epsilon$).
    #[must_use]
    pub fn pow(self, p: f64) -> Self {
        Self::new(self.real.powf(p), p * self.dual * self.real.powf(p - 1.0))
    }
}

impl From<f64> for DualNumber {
    fn from(value: f64) -> Self {
        Self::constant(value)
    }
}

impl From<i64> for DualNumber {
    fn from(value: i64) -> Self {
        Self::constant(value as f64)
    }
}

impl Add for DualNumber {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.real + rhs.real, self.dual + rhs.dual)
    }
}

impl Sub for DualNumber {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.real - rhs.real, self.dual - rhs.dual)
    }
}

impl Neg for DualNumber {
    type Output = Self;
    fn neg(self) -> Self::Output {
        Self::new(-self.real, -self.dual)
    }
}

impl Mul for DualNumber {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self::Output {
        Self::new(
            self.real * rhs.real,
            self.real * rhs.dual + self.dual * rhs.real,
        )
    }
}

impl Div for DualNumber {
    type Output = Self;
    fn div(self, rhs: Self) -> Self::Output {
        assert!(rhs.real != 0.0, "Division by zero in DualNumber division");
        let r2 = rhs.real * rhs.real;
        Self::new(
            self.real / rhs.real,
            (self.dual * rhs.real - self.real * rhs.dual) / r2,
        )
    }
}

impl Add<f64> for DualNumber {
    type Output = Self;
    fn add(self, rhs: f64) -> Self::Output {
        Self::new(self.real + rhs, self.dual)
    }
}

impl Sub<f64> for DualNumber {
    type Output = Self;
    fn sub(self, rhs: f64) -> Self::Output {
        Self::new(self.real - rhs, self.dual)
    }
}

impl Mul<f64> for DualNumber {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self::Output {
        Self::new(self.real * rhs, self.dual * rhs)
    }
}

impl Div<f64> for DualNumber {
    type Output = Self;
    fn div(self, rhs: f64) -> Self::Output {
        assert!(rhs != 0.0, "Division by zero in DualNumber scalar division");
        Self::new(self.real / rhs, self.dual / rhs)
    }
}
