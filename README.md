# plato-predict

> Time series prediction primitives for PLATO — last value, moving average, exponential smoothing and a fitted line

## What This Does

plato-predict provides lightweight statistical forecasts for tile streams. No ML frameworks required. It has four: naive (last value), moving average, simple exponential smoothing and a least-squares line, plus z-score anomaly flags, error measures and forward-chaining cross-validation. ARIMA is not implemented: the `Arima` variant returns `NotSupported`.

## The Key Idea

Before deploying a neural network, try statistics. A naive predictor ("tomorrow will be like today") is surprisingly hard to beat. Moving average smooths out noise. Exponential smoothing weights recent observations more. Linear regression captures trends.

## Install

```bash
cargo add plato-predict
```

## Quick Start

```rust
use plato_predict::*;

fn main() -> Result<(), PredictError> {
    let ts = TimeSeries::from_tiles(&[
        (1000, 20.0), (2000, 21.0), (3000, 22.0),
        (4000, 23.0), (5000, 24.0),
    ]);

    let p = exponential_smoothing_predict(&ts, 0.3, 1)?;
    println!("Predicted: {:.1} (error so far: {:?})", p.value, p.error_std);

    // A line can be read at any timestamp.
    let fit = linear_regression_fit(&ts)?;
    println!("At 6000: {:.1}", linear_regression_predict(&fit, 6000)?.value);

    for score in detect_anomalies(&ts, 1.2)? {
        if score.is_anomaly {
            println!("Anomaly at value {:.1} (score: {:.2})", score.value, score.score);
        }
    }
    Ok(())
}
```

## API Reference

| Item | Description |
|---|---|
| `TimeSeries { values, timestamps }` | Observations. `from_tiles()`, `train_test_split()` |
| `naive_predict`, `moving_average_predict`, `exponential_smoothing_predict` | Flat forecasts |
| `linear_regression_fit`, `linear_regression_predict`, `residual_analysis` | Line of value against timestamp |
| `detect_anomalies` | z-score flag per observation |
| `cross_validate` | Mean absolute error per fold, training only on earlier values |
| `mean_absolute_error`, `root_mean_square_error` | Error measures |

Everything that can fail returns `Result<_, PredictError>`: empty series, NaN, infinity, mismatched lengths and out-of-range parameters are errors.

## Limits

- `error_std` is the root mean square of past errors, not a probability or a confidence interval.
- With `n` values no z-score can exceed `(n - 1) / sqrt(n)`, so a threshold of 3 flags nothing in 10 or fewer values.
- The `horizon` of a flat forecast is recorded but does not change the value.

## Testing

`cargo test`

## License

MIT
