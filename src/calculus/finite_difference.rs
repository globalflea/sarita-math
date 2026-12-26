// Copyright (c) 2026 the Sarita project authors
//
// finite_difference.rs
// sarita_math::calculus
//
// Numerical differentiation using adaptive central finite differences:
// scalar derivative, multivariate gradient, symmetric Hessian, and Jacobian.

use crate::linalg::{Matrix, Vector};

/// Numerical differentiation using adaptive central finite differences.
#[derive(Debug, Clone, Copy)]
pub struct FiniteDifference;

impl FiniteDifference {
    /// Square root of 64-bit IEEE-754 machine epsilon ($\sqrt{\varepsilon} \approx 1.490116 \times 10^{-8}$).
    const SQRT_EPS: f64 = 1.490_116_119_384_765_6e-8;
    /// Cube root of 64-bit IEEE-754 machine epsilon ($\varepsilon^{1/3} \approx 6.055454 \times 10^{-6}$).
    const CBRT_EPS: f64 = 6.055_454_452_393_339_5e-6;

    /// Computes the first derivative of a scalar function $f'(x)$ via central finite difference.
    #[must_use]
    pub fn derivative<F>(f: F, x: f64) -> f64
    where
        F: Fn(f64) -> f64,
    {
        let h = Self::SQRT_EPS * x.abs().max(1.0);
        let x_plus = x + h;
        let x_minus = x - h;
        let actual_h = (x_plus - x_minus) * 0.5;
        (f(x_plus) - f(x_minus)) / (2.0 * actual_h)
    }

    /// First derivative via the fourth-order central 5-point stencil
    /// $$f'(x) \approx \frac{f(x-2h) - 8f(x-h) + 8f(x+h) - f(x+2h)}{12h},$$
    /// truncation error $O(h^4)$. Uses $h = \varepsilon^{1/5}\max(|x|, 1)$ (rounded so $x + h$ is exact),
    /// which balances truncation and rounding error at roughly $\varepsilon^{4/5} \approx 10^{-13}$ relative
    /// when $f$ varies on a scale comparable to $\max(|x|, 1)$. If $f$ varies much faster than that
    /// (e.g. $e^x$ at $x = 20$), the larger step makes the $O(h^4)$ term dominate and
    /// [`derivative`](Self::derivative) can be more accurate.
    #[must_use]
    pub fn derivative_five_point<F>(f: F, x: f64) -> f64
    where
        F: Fn(f64) -> f64,
    {
        // ε^{1/5} for IEEE-754 binary64.
        const FIFTH_ROOT_EPS: f64 = 7.400_959_797_414_05e-4;
        let h_nominal = FIFTH_ROOT_EPS * x.abs().max(1.0);
        let h = (x + h_nominal) - x;
        (f(x - 2.0 * h) - 8.0 * f(x - h) + 8.0 * f(x + h) - f(x + 2.0 * h)) / (12.0 * h)
    }

    /// Computes the gradient vector ($\nabla f(x)$) of a multidimensional scalar function.
    #[must_use]
    pub fn gradient<F>(f: F, x: &Vector) -> Vector
    where
        F: Fn(&Vector) -> f64,
    {
        let n = x.count();
        let mut grad = vec![0.0; n];
        let mut x_perturbed = x.clone();

        for i in 0..n {
            let xi = x[i];
            let h = Self::SQRT_EPS * xi.abs().max(1.0);
            x_perturbed[i] = xi + h;
            let f_plus = f(&x_perturbed);
            x_perturbed[i] = xi - h;
            let f_minus = f(&x_perturbed);
            x_perturbed[i] = xi;

            grad[i] = (f_plus - f_minus) / (2.0 * h);
        }

        Vector::new(grad)
    }

    /// Computes the symmetric Hessian matrix ($\nabla^2 f(x)$) of second partial derivatives.
    #[must_use]
    pub fn hessian<F>(f: F, x: &Vector) -> Matrix
    where
        F: Fn(&Vector) -> f64,
    {
        let n = x.count();
        let mut h_data = vec![0.0; n * n];
        let f0 = f(x);
        let mut x_perturbed = x.clone();

        for i in 0..n {
            let xi = x[i];
            let hi = Self::CBRT_EPS * xi.abs().max(1.0);

            x_perturbed[i] = xi + hi;
            let f_plus = f(&x_perturbed);
            x_perturbed[i] = xi - hi;
            let f_minus = f(&x_perturbed);
            x_perturbed[i] = xi;

            h_data[i * n + i] = (f_plus - 2.0 * f0 + f_minus) / (hi * hi);

            for j in (i + 1)..n {
                let xj = x[j];
                let hj = Self::CBRT_EPS * xj.abs().max(1.0);

                x_perturbed[i] = xi + hi;
                x_perturbed[j] = xj + hj;
                let f_pp = f(&x_perturbed);

                x_perturbed[i] = xi + hi;
                x_perturbed[j] = xj - hj;
                let f_pm = f(&x_perturbed);

                x_perturbed[i] = xi - hi;
                x_perturbed[j] = xj + hj;
                let f_mp = f(&x_perturbed);

                x_perturbed[i] = xi - hi;
                x_perturbed[j] = xj - hj;
                let f_mm = f(&x_perturbed);

                x_perturbed[i] = xi;
                x_perturbed[j] = xj;

                let d2f = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj);
                h_data[i * n + j] = d2f;
                h_data[j * n + i] = d2f;
            }
        }

        Matrix::new(n, n, h_data)
    }

    /// Computes the Jacobian matrix ($J F(x)$) for a vector-valued function $F: \mathbb{R}^n \to \mathbb{R}^m$.
    #[must_use]
    pub fn jacobian<F>(f: F, x: &Vector) -> Matrix
    where
        F: Fn(&Vector) -> Vector,
    {
        let n = x.count();
        let f0 = f(x);
        let m = f0.count();
        let mut j_data = vec![0.0; m * n];
        let mut x_perturbed = x.clone();

        for j in 0..n {
            let xj = x[j];
            let h = Self::SQRT_EPS * xj.abs().max(1.0);

            x_perturbed[j] = xj + h;
            let f_plus = f(&x_perturbed);
            x_perturbed[j] = xj - h;
            let f_minus = f(&x_perturbed);
            x_perturbed[j] = xj;

            let actual_h = 2.0 * h;
            for i in 0..m {
                j_data[i * n + j] = (f_plus[i] - f_minus[i]) / actual_h;
            }
        }

        Matrix::new(m, n, j_data)
    }
}
