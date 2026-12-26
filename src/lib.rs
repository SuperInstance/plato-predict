//! # plato-predict
//!
//! Simple forecasts for a series of values: last value, moving average, exponential
//! smoothing and a least-squares line. Empty, non-finite or impossible input is an error.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

/// A time series: observed values paired with timestamps (millisecond epoch).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeSeries {
    pub values: Vec<f64>,
    pub timestamps: Vec<u64>,
}

/// Why a request could not be answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictError {
    /// The series or slice holds too few values for this request.
    TooFewValues,
    /// `values` and `timestamps`, or two compared slices, differ in length.
    LengthMismatch,
    /// An input is NaN or infinite, or the result does not fit in an `f64`.
    NotFinite,
    /// A parameter is outside its allowed range.
    BadParameter,
    /// ARIMA is not implemented.
    NotSupported,
}

impl std::fmt::Display for PredictError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TooFewValues => "too few values",
            Self::LengthMismatch => "lengths differ",
            Self::NotFinite => "a value is NaN, infinite or too large",
            Self::BadParameter => "parameter out of range",
            Self::NotSupported => "not supported",
        })
    }
}

impl std::error::Error for PredictError {}

/// Available prediction models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PredictionModel {
    Naive,
    MovingAverage,
    ExponentialSmoothing,
    LinearRegression,
    /// Not implemented: asking for it returns [`PredictError::NotSupported`].
    Arima,
}

/// A single prediction result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prediction {
    pub value: f64,
    /// Root mean square of the model's errors on the series it was given, in the
    /// units of the values. `None` when there are too few values to measure it.
    /// It is not a probability and says nothing certain about the next value.
    pub error_std: Option<f64>,
    pub horizon: usize,
    pub model: PredictionModel,
}

/// A fitted straight line.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFit {
    pub model: PredictionModel,
    /// `[slope per timestamp unit, value at origin]`.
    pub params: Vec<f64>,
    /// Timestamp the line is measured from.
    pub origin: u64,
    /// `None` when fewer than three points were fitted.
    pub residual_std: Option<f64>,
    pub fitted: Vec<f64>,
}

/// Anomaly score for a single observation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnomalyScore {
    pub value: f64,
    pub score: f64,
    pub threshold: f64,
    pub is_anomaly: bool,
}

fn finite(x: f64) -> Result<f64, PredictError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(PredictError::NotFinite)
    }
}

/// Mean, without overflow for large finite values.
fn mean(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    v.iter().map(|x| x / n).sum()
}

/// Root mean square, without overflow or underflow of the squares.
fn rms(v: &[f64], divisor: usize) -> Result<f64, PredictError> {
    let big = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if big == 0.0 {
        return Ok(0.0);
    }
    finite(big)?;
    let sum: f64 = v.iter().map(|x| (x / big).powi(2)).sum();
    finite(big * (sum / divisor as f64).sqrt())
}

// ---------------------------------------------------------------------------
// TimeSeries helpers
// ---------------------------------------------------------------------------

impl TimeSeries {
    /// Build a `TimeSeries` from a slice of `(timestamp, value)` tuples.
    pub fn from_tiles(values: &[(u64, f64)]) -> Self {
        let (timestamps, vals): (Vec<u64>, Vec<f64>) = values.iter().copied().unzip();
        Self {
            values: vals,
            timestamps,
        }
    }

    fn check(&self, min: usize) -> Result<(), PredictError> {
        if self.values.len() != self.timestamps.len() {
            Err(PredictError::LengthMismatch)
        } else if self.values.len() < min {
            Err(PredictError::TooFewValues)
        } else if self.values.iter().any(|v| !v.is_finite()) {
            Err(PredictError::NotFinite)
        } else {
            Ok(())
        }
    }

    fn slice(&self, from: usize, to: usize) -> TimeSeries {
        TimeSeries {
            values: self.values[from..to].to_vec(),
            timestamps: self.timestamps[from..to].to_vec(),
        }
    }

    /// Split into training and test sets, each at least one value long.
    /// `ratio` (0 to 1) is the fraction used for training.
    pub fn train_test_split(&self, ratio: f64) -> Result<(TimeSeries, TimeSeries), PredictError> {
        self.check(2)?;
        if !(0.0..=1.0).contains(&ratio) {
            return Err(PredictError::BadParameter);
        }
        let n = self.values.len();
        let split = (((n as f64) * ratio).round() as usize).clamp(1, n - 1);
        Ok((self.slice(0, split), self.slice(split, n)))
    }
}

// ---------------------------------------------------------------------------
// Prediction functions
// ---------------------------------------------------------------------------

fn flat(
    value: f64,
    errors: &[f64],
    horizon: usize,
    model: PredictionModel,
) -> Result<Prediction, PredictError> {
    Ok(Prediction {
        value: finite(value)?,
        error_std: if errors.is_empty() {
            None
        } else {
            Some(rms(errors, errors.len())?)
        },
        horizon,
        model,
    })
}

/// Naive prediction: propagate the last observed value.
pub fn naive_predict(series: &TimeSeries, horizon: usize) -> Result<Prediction, PredictError> {
    series.check(1)?;
    let v = &series.values;
    let errors: Vec<f64> = v.windows(2).map(|w| w[1] - w[0]).collect();
    flat(v[v.len() - 1], &errors, horizon, PredictionModel::Naive)
}

/// Moving-average prediction using the last `window` values (1 to the series length).
pub fn moving_average_predict(
    series: &TimeSeries,
    window: usize,
    horizon: usize,
) -> Result<Prediction, PredictError> {
    series.check(1)?;
    let v = &series.values;
    if window == 0 {
        return Err(PredictError::BadParameter);
    }
    if window > v.len() {
        return Err(PredictError::TooFewValues);
    }
    // A running sum keeps this linear in the series length.
    let w = window as f64;
    let mut avg = mean(&v[..window]);
    let mut errors = Vec::with_capacity(v.len() - window);
    for i in window..v.len() {
        errors.push(v[i] - avg);
        avg += v[i] / w - v[i - window] / w;
    }
    let last = mean(&v[v.len() - window..]);
    flat(last, &errors, horizon, PredictionModel::MovingAverage)
}

/// Simple exponential smoothing forecast, `alpha` from 0 to 1.
pub fn exponential_smoothing_predict(
    series: &TimeSeries,
    alpha: f64,
    horizon: usize,
) -> Result<Prediction, PredictError> {
    series.check(1)?;
    if !(0.0..=1.0).contains(&alpha) {
        return Err(PredictError::BadParameter);
    }
    let mut level = series.values[0];
    let mut errors = Vec::with_capacity(series.values.len() - 1);
    for &v in &series.values[1..] {
        errors.push(v - level);
        level = alpha * v + (1.0 - alpha) * level;
    }
    flat(
        level,
        &errors,
        horizon,
        PredictionModel::ExponentialSmoothing,
    )
}

/// Least-squares line of value against timestamp. Needs at least two different
/// timestamps.
pub fn linear_regression_fit(series: &TimeSeries) -> Result<ModelFit, PredictError> {
    series.check(2)?;
    let origin = series.timestamps[0];
    let xs: Vec<f64> = series
        .timestamps
        .iter()
        .map(|&t| (i128::from(t) - i128::from(origin)) as f64)
        .collect();
    let x_mean = mean(&xs);
    let y_mean = mean(&series.values);

    let mut num = 0.0;
    let mut den = 0.0;
    for (x, y) in xs.iter().zip(&series.values) {
        let dx = x - x_mean;
        num += dx * (y - y_mean);
        den += dx * dx;
    }
    if den == 0.0 {
        return Err(PredictError::BadParameter);
    }

    let slope = finite(num / den)?;
    let at_origin = finite(y_mean - slope * x_mean)?;
    let fitted: Vec<f64> = xs.iter().map(|&x| slope * x + at_origin).collect();
    let residuals: Vec<f64> = fitted
        .iter()
        .zip(&series.values)
        .map(|(f, v)| v - f)
        .collect();
    let residual_std = if residuals.len() > 2 {
        Some(rms(&residuals, residuals.len() - 2)?)
    } else {
        None
    };

    Ok(ModelFit {
        model: PredictionModel::LinearRegression,
        params: vec![slope, at_origin],
        origin,
        residual_std,
        fitted,
    })
}

/// Value of a fitted line at timestamp `at`.
pub fn linear_regression_predict(fit: &ModelFit, at: u64) -> Result<Prediction, PredictError> {
    let [slope, at_origin] = fit.params[..] else {
        return Err(PredictError::BadParameter);
    };
    let x = (i128::from(at) - i128::from(fit.origin)) as f64;
    Ok(Prediction {
        value: finite(slope * x + at_origin)?,
        error_std: fit.residual_std,
        horizon: 1,
        model: PredictionModel::LinearRegression,
    })
}

/// Residuals of a fitted line against the series it was fitted to.
pub fn residual_analysis(fit: &ModelFit, series: &TimeSeries) -> Result<Vec<f64>, PredictError> {
    series.check(1)?;
    if fit.fitted.len() != series.values.len() {
        return Err(PredictError::LengthMismatch);
    }
    series
        .values
        .iter()
        .zip(&fit.fitted)
        .map(|(actual, predicted)| finite(actual - predicted))
        .collect()
}

/// Flag values whose z-score (distance from the mean in sample standard
/// deviations) is above `threshold_std`.
///
/// With `n` values no z-score can exceed `(n - 1) / sqrt(n)`, so a threshold of 3
/// flags nothing in a series of 10 or fewer.
pub fn detect_anomalies(
    series: &TimeSeries,
    threshold_std: f64,
) -> Result<Vec<AnomalyScore>, PredictError> {
    series.check(2)?;
    if threshold_std.is_nan() || threshold_std < 0.0 {
        return Err(PredictError::BadParameter);
    }
    let m = mean(&series.values);
    let deviations: Vec<f64> = series.values.iter().map(|v| v - m).collect();
    // Equal values must not be scored against rounding noise in the mean.
    let constant = series.values.iter().all(|&v| v == series.values[0]);
    let std = rms(&deviations, series.values.len() - 1)?;
    Ok(series
        .values
        .iter()
        .zip(&deviations)
        .map(|(&value, d)| {
            let score = if constant { 0.0 } else { d.abs() / std };
            AnomalyScore {
                value,
                score,
                threshold: threshold_std,
                is_anomaly: score > threshold_std,
            }
        })
        .collect())
}

/// Forward-chaining cross-validation: the series is cut into `folds + 1` blocks,
/// and block `k + 1` is forecast from the blocks before it only. Returns one mean
/// absolute error per fold. The moving average uses a window of up to 3, and
/// exponential smoothing an `alpha` of 0.3.
pub fn cross_validate(
    series: &TimeSeries,
    model: PredictionModel,
    folds: usize,
) -> Result<Vec<f64>, PredictError> {
    if model == PredictionModel::Arima {
        return Err(PredictError::NotSupported);
    }
    series.check(2)?;
    let n = series.values.len();
    if folds == 0 {
        return Err(PredictError::BadParameter);
    }
    if folds >= n {
        return Err(PredictError::TooFewValues);
    }
    let size = n / (folds + 1);
    (0..folds)
        .map(|k| {
            // The first block takes the remainder.
            let start = n - (folds - k) * size;
            let train = series.slice(0, start);
            let test = series.slice(start, start + size);
            let predicted: Vec<f64> = match model {
                PredictionModel::Naive => vec![naive_predict(&train, 1)?.value; size],
                PredictionModel::MovingAverage => {
                    vec![moving_average_predict(&train, 3.min(start), 1)?.value; size]
                }
                PredictionModel::ExponentialSmoothing => {
                    vec![exponential_smoothing_predict(&train, 0.3, 1)?.value; size]
                }
                PredictionModel::LinearRegression => {
                    let fit = linear_regression_fit(&train)?;
                    test.timestamps
                        .iter()
                        .map(|&t| linear_regression_predict(&fit, t).map(|p| p.value))
                        .collect::<Result<_, _>>()?
                }
                PredictionModel::Arima => return Err(PredictError::NotSupported),
            };
            mean_absolute_error(&predicted, &test.values)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Error metrics
// ---------------------------------------------------------------------------

fn differences(predicted: &[f64], actual: &[f64]) -> Result<Vec<f64>, PredictError> {
    if predicted.len() != actual.len() {
        return Err(PredictError::LengthMismatch);
    }
    if predicted.is_empty() {
        return Err(PredictError::TooFewValues);
    }
    predicted
        .iter()
        .zip(actual)
        .map(|(p, a)| finite(p - a))
        .collect()
}

/// Mean Absolute Error of two equally long, non-empty slices.
pub fn mean_absolute_error(predicted: &[f64], actual: &[f64]) -> Result<f64, PredictError> {
    let d: Vec<f64> = differences(predicted, actual)?
        .iter()
        .map(|x| x.abs())
        .collect();
    finite(mean(&d))
}

/// Root Mean Square Error of two equally long, non-empty slices.
pub fn root_mean_square_error(predicted: &[f64], actual: &[f64]) -> Result<f64, PredictError> {
    let d = differences(predicted, actual)?;
    rms(&d, d.len())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use PredictError::*;

    const T0: u64 = 1_700_000_000_000;

    fn s(v: &[f64]) -> TimeSeries {
        let tiles: Vec<(u64, f64)> = v
            .iter()
            .enumerate()
            .map(|(i, &x)| (T0 + i as u64 * 1000, x))
            .collect();
        TimeSeries::from_tiles(&tiles)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * (1.0 + b.abs())
    }

    fn rand(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed % 2001) as f64 / 10.0 - 100.0
    }

    #[test]
    fn line_is_fitted_against_timestamps() {
        let e = cross_validate(
            &s(&[1., 2., 3., 4., 5., 6.]),
            PredictionModel::LinearRegression,
            2,
        );
        assert!(e.unwrap().iter().all(|x| x.abs() < 1e-9));
        let fit = linear_regression_fit(&s(&[1., 3., 5.])).unwrap();
        assert!(close(
            linear_regression_predict(&fit, T0 + 5000).unwrap().value,
            11.0
        ));
    }

    #[test]
    fn least_squares_matches_normal_equations() {
        let mut seed = 7;
        for n in 2..30 {
            let v: Vec<f64> = (0..n).map(|_| rand(&mut seed)).collect();
            let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
            let (nf, sx, sy) = (n as f64, x.iter().sum::<f64>(), v.iter().sum::<f64>());
            let sxx: f64 = x.iter().map(|a| a * a).sum();
            let sxy: f64 = x.iter().zip(&v).map(|(a, b)| a * b).sum();
            let slope = (nf * sxy - sx * sy) / (nf * sxx - sx * sx);
            let fit = linear_regression_fit(&s(&v)).unwrap();
            assert!(close(fit.params[0] * 1000.0, slope));
            assert!(close(fit.params[1], (sy - slope * sx) / nf));
        }
    }

    #[test]
    fn forecasts_and_their_errors_match_a_direct_computation() {
        let mut seed = 11;
        for n in 1..25 {
            let v: Vec<f64> = (0..n).map(|_| rand(&mut seed)).collect();
            for w in 1..=n {
                let avg = |end: usize| v[end - w..end].iter().sum::<f64>() / w as f64;
                let p = moving_average_predict(&s(&v), w, 1).unwrap();
                assert!(close(p.value, avg(n)));
                let sq: f64 = (w..n).map(|i| (v[i] - avg(i)).powi(2)).sum();
                match p.error_std {
                    Some(e) => assert!(close(e, (sq / (n - w) as f64).sqrt())),
                    None => assert_eq!(w, n),
                }
            }
        }
        let p = exponential_smoothing_predict(&s(&[0., 10., 10.]), 0.5, 1).unwrap();
        assert!(close(p.value, 7.5));
        assert!(close(p.error_std.unwrap(), 62.5_f64.sqrt()));
        assert_eq!(naive_predict(&s(&[4.]), 1).unwrap().error_std, None);
    }

    #[test]
    fn missing_or_impossible_input_is_an_error() {
        let empty = s(&[]);
        assert_eq!(naive_predict(&empty, 1).unwrap_err(), TooFewValues);
        assert_eq!(
            moving_average_predict(&empty, 3, 1).unwrap_err(),
            TooFewValues
        );
        assert_eq!(
            cross_validate(&empty, PredictionModel::Naive, 3).unwrap_err(),
            TooFewValues
        );
        assert_eq!(mean_absolute_error(&[], &[]).unwrap_err(), TooFewValues);
        assert_eq!(
            root_mean_square_error(&[1.], &[1., 9.]).unwrap_err(),
            LengthMismatch
        );
        let nan = s(&[1., f64::NAN, 100.]);
        assert_eq!(detect_anomalies(&nan, 1.0).unwrap_err(), NotFinite);
        let broken = TimeSeries {
            values: vec![1., 2., 3.],
            timestamps: vec![],
        };
        assert_eq!(broken.train_test_split(0.5).unwrap_err(), LengthMismatch);
        assert_eq!(
            exponential_smoothing_predict(&s(&[1.]), f64::NAN, 1).unwrap_err(),
            BadParameter
        );
        assert_eq!(
            cross_validate(&s(&[1., 2., 3.]), PredictionModel::Arima, 1).unwrap_err(),
            NotSupported
        );
    }

    #[test]
    fn extreme_magnitudes() {
        let mut v = vec![0.0; 20];
        v.push(1e-13);
        assert!(detect_anomalies(&s(&v), 3.0).unwrap()[20].is_anomaly);
        assert!(detect_anomalies(&s(&[0.1; 30]), 0.0)
            .unwrap()
            .iter()
            .all(|a| !a.is_anomaly && a.score == 0.0));
        let big = detect_anomalies(&s(&[1e300, -1e300, 1e300]), 1.0).unwrap();
        assert!(big[1].score > 1.0 && big[1].score < 1.2);
    }

    #[test]
    fn split_keeps_every_value() {
        let (a, b) = s(&[1., 2., 3., 4.]).train_test_split(1.0).unwrap();
        assert_eq!((a.values.len(), b.values.len()), (3, 1));
    }
}
