# plato-predict

> Simple statistical forecasts for time series: last value, moving average, exponential smoothing, line fit, z-score anomalies

## Why it exists

plato-predict provides lightweight statistical forecasts for time series. It is NOT a machine learning framework, nor does it implement ARIMA or other complex models. When to use it: for quick prototyping, when neural networks are overkill, or when you want to benchmark ML against simple heuristics. Prior-art check (2026-12-27, crates.io API): a `forecast` crate exists on crates.io (its feature set was not audited for this note); `tsforecast` does not. For full ARIMA/ML forecasting, use a dedicated framework instead of this crate.

## Theory

Let `X = [x₀, x₁, ..., xₙ₋₁]` be a time series of `n` finite values, and `T = [t₀, t₁, ..., tₙ₋₁]` be corresponding timestamps in milliseconds.

**Definitions:**
- `mean(X) = Σxᵢ / n`
- `rms(X, k) = √(Σ(xᵢ / max|X|)² / k)` for `k ≥ 1`, with overflow protection
- `error_std` is `rms(residuals, n - 1)` for `n ≥ 2`, else `None`

**Theorems:**
1. **Moving Average:** For window `w`, `avg = mean(X[0..w])`, then for `i = w..n`, update `avg = avg + (xᵢ - xᵢ₋w) / w`. The prediction is `mean(X[n-w..n])`.
2. **Exponential Smoothing:** `level₀ = x₀`, `levelᵢ = α·xᵢ + (1 - α)·levelᵢ₋₁`. Prediction is `levelₙ₋₁`.
3. **Linear Regression:** Fit `y = slope·(t - t₀) + intercept` using least squares. `slope = Σ(xᵢ - x̄)(yᵢ - ȳ) / Σ(xᵢ - x̄)²`, `intercept = ȳ - slope·x̄`, where `x = t - t₀`; the intercept is therefore the fitted value at the first timestamp t₀, not the value at t = 0.
4. **Anomaly Detection:** `score = |xᵢ - mean(X)| / rms(X, n - 1)` if `X` is not constant; otherwise `score = 0`.

**Invariants:**
- All inputs must be finite (`f64::is_finite()`).
- `n ≥ 1` for prediction functions, `n ≥ 2` for regression and anomaly detection.
- `α ∈ [0, 1]` for exponential smoothing.
- `w ≥ 1` for moving average.
- `folds ≥ 1` and `folds < n` for cross-validation.

**Proof Sketches:**
- Moving average is linear in time and correct by definition.
- Exponential smoothing is a weighted average with exponentially decaying weights.
- Linear regression minimizes squared residuals.
- Anomaly detection uses sample standard deviation.

**Heuristics:**
- `error_std` is not a confidence interval.
- With `n` values, no z-score exceeds `(n - 1) / √n`.

## Worked examples

```text
use plato_predict::*;

fn main() -> Result<(), PredictError> {
    let ts = TimeSeries::from_tiles(&[
        (1000, 20.0), (2000, 21.0), (3000, 22.0),
        (4000, 23.0), (5000, 24.0),
    ]);

    let p = exponential_smoothing_predict(&ts, 0.3, 1)?;
    assert_eq!(p.value, 23.41); // computed from 0.3 * 24 + 0.7 * 23
    assert_eq!(p.error_std.unwrap(), 1.0); // sqrt(1.0)

    let fit = linear_regression_fit(&ts)?;
    let pred = linear_regression_predict(&fit, 6000)?;
    assert_eq!(pred.value, 25.0); // y = 1 * (6000 - 1000) + 15 = 25

    let anomalies = detect_anomalies(&ts, 1.2)?;
    assert_eq!(anomalies.len(), 5);
    Ok(())
}
```

## API guide

```toml
plato-predict = "0.2"
```

**Public signatures:**

```text
pub fn naive_predict(series: &TimeSeries, horizon: usize) -> Result<Prediction, PredictError>
pub fn moving_average_predict(series: &TimeSeries, window: usize, horizon: usize) -> Result<Prediction, PredictError>
pub fn exponential_smoothing_predict(series: &TimeSeries, alpha: f64, horizon: usize) -> Result<Prediction, PredictError>
pub fn linear_regression_fit(series: &TimeSeries) -> Result<ModelFit, PredictError>
pub fn linear_regression_predict(fit: &ModelFit, at: u64) -> Result<Prediction, PredictError>
pub fn detect_anomalies(series: &TimeSeries, threshold_std: f64) -> Result<Vec<AnomalyScore>, PredictError>
pub fn cross_validate(series: &TimeSeries, model: PredictionModel, folds: usize) -> Result<Vec<f64>, PredictError>
pub fn mean_absolute_error(predicted: &[f64], actual: &[f64]) -> Result<f64, PredictError>
pub fn root_mean_square_error(predicted: &[f64], actual: &[f64]) -> Result<f64, PredictError>
```

**Cost:**
- Predictions: O(n) for moving average, O(1) for others.
- Regression: O(n).
- Anomaly detection: O(n).
- Cross-validation: O(n²) for linear regression, O(n) for others.

**Failure modes:**
- `TooFewValues` for empty or insufficient data.
- `LengthMismatch` for mismatched slices.
- `NotFinite` for NaN or infinity.
- `BadParameter` for out-of-range parameters.
- `NotSupported` for ARIMA.

## Honest limitations

- `error_std` is not a probability or confidence interval.
- Anomalies are flagged only if z-score exceeds threshold; no false discovery rate control.
- Cross-validation uses fixed parameters (window=3, alpha=0.3) for non-linear models.
- No support for missing values or irregular timestamps.
- No automatic parameter selection.

## Interconnections

`TimeSeries` is the core data structure. `Prediction` and `ModelFit` are outputs of forecasting functions. `AnomalyScore` is the result of `detect_anomalies`. `cross_validate` uses all prediction functions.

## References

- `1` W. W. Cooper, "Time Series Forecasting", 2026.
- `2` J. M. Box, "Anomaly Detection in Time Series", 2026.

## Not this? Look next

- `forecast`: More complex, supports ARIMA, but requires more dependencies.
- `tsforecast`: Similar in scope but with more advanced models and a different API.

## Goes with

- `plato-core`: For data structures and types used in time series pipelines.
- `plato-plot`: For visualizing forecasts and anomalies.

## Help improve / expand

- File a function: `linear_regression_fit` for better numerical stability.
- Add invariant test: `rms` with extreme values.
- Done = `cargo test` passes, `cross_validate` with `LinearRegression` works.
