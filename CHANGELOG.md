# Changelog

## 0.2.0

Breaking: prediction, fitting, cross-validation and error functions return `Result`.

- The line is fitted against timestamps; before, it was fitted against the index and evaluated at a timestamp.
- Cross-validation trains only on values before each test block, and no longer panics on an empty series.
- `Prediction::confidence` is replaced by `error_std`, the measured error.
- `Arima` returns `NotSupported`; it ran exponential smoothing before.
- Empty, NaN and mismatched input is an error instead of NaN, zero or a panic.
- Very small and very large values are scored correctly.
- All earlier unit tests are kept; those that expected 0 for empty input, or compared slices of different lengths, are corrected.
- Unused `uuid` dependency removed. Licence is now MIT.
- The README now describes functions that exist.
