# Sarita Math

Numerical mathematics in Rust: dense linear algebra, Fourier transforms and spectral estimates, probability
distributions, calculus, interpolation, optimization and quantitative finance. It is a library; there is nothing to run.

- `linalg`: vectors and matrices; LU, Cholesky, QR, singular value and symmetric eigenvalue decompositions; least
  squares and principal components; Fourier transforms of any length, cosine and sine transforms, periodograms; set
  operations.
- `signal`: the maximal overlap discrete wavelet transform.
- `distributions` and `stats`: normal, Student's t, Weibull, exponential and uniform distributions, special functions,
  weighted sampling.
- `calculus`: automatic differentiation with dual numbers, finite differences, adaptive Gauss–Kronrod integration.
- `interpolation`: monotone cubic Hermite and Akima splines.
- `optimize`: L-BFGS, line searches, Nelder–Mead.
- `quant`: Black–Scholes prices and sensitivities, implied volatility, day counts, market calendars, yield curves, bonds.

## Status

Version 0.x: the interface may change between versions.

## Use

The crate is not on crates.io. Depend on it by git tag (replace `<tag>` with one from the repository's tag list):

```toml
[dependencies]
sarita-math = { git = "https://github.com/globalflea/sarita-math", tag = "<tag>" }
```

It has no optional features. It depends on [sarita-core](https://github.com/globalflea/sarita-core), which cargo fetches
the same way.

## Build and test

Needs Rust 1.88 or newer.

```sh
cargo build
cargo test
```

## How this was built

Much of this code was written with AI coding assistants, Anthropic's Claude and Google's Gemini, under the author's direction and review. The author is responsible for it.

## Licence

Apache License, Version 2.0; parts are derived from projects under the BSD and zlib licences. See [LICENSE](LICENSE),
[NOTICE](NOTICE) and [LICENSES](LICENSES).
