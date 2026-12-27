use plato_predict::*;

#[test]
fn moving_average_theorem_correctness() {
    let ts = TimeSeries::from_tiles(&[(1, 10.0), (2, 20.0), (3, 30.0), (4, 40.0), (5, 50.0)]);
    let p = moving_average_predict(&ts, 3, 1).unwrap();
    // Theorem: avg = mean(X[0..w]) = mean([10, 20, 30]) = 20
    // Then for i = 3..5, update avg = avg + (xᵢ - xᵢ₋w) / w
    // i=3: avg = 20 + (40 - 10) / 3 = 20 + 10 = 30
    // i=4: avg = 30 + (50 - 20) / 3 = 30 + 10 = 40
    // Prediction is mean(X[n-w..n]) = mean([30, 40, 50]) = 40
    assert!((p.value - 40.0).abs() < 1e-9);
}

#[test]
fn exponential_smoothing_theorem_correctness() {
    let ts = TimeSeries::from_tiles(&[(1, 10.0), (2, 20.0), (3, 30.0)]);
    let p = exponential_smoothing_predict(&ts, 0.5, 1).unwrap();
    // level₀ = x₀ = 10
    // level₁ = α·x₁ + (1 - α)·level₀ = 0.5·20 + 0.5·10 = 15
    // level₂ = α·x₂ + (1 - α)·level₁ = 0.5·30 + 0.5·15 = 22.5
    // Prediction is level₂ = 22.5
    assert!((p.value - 22.5).abs() < 1e-9);
}

#[test]
fn linear_regression_theorem_correctness() {
    let ts = TimeSeries::from_tiles(&[(1000, 10.0), (2000, 20.0), (3000, 30.0)]);
    let fit = linear_regression_fit(&ts).unwrap();
    // Fit y = slope·(t - t₀) + intercept
    // slope = Σ(xᵢ - x̄)(yᵢ - ȳ) / Σ(xᵢ - x̄)²
    // x̄ = 2000, ȳ = 20
    // numerator = (1000-2000)(10-20) + (2000-2000)(20-20) + (3000-2000)(30-20) = 10000 + 0 + 10000 = 20000
    // denominator = (1000)² + 0 + (1000)² = 2000000
    // slope = 20000 / 2000000 = 0.01
    // intercept = 20 - 0.01 * 2000 = 0
    // params[0] is the slope (0.01 per time unit). params[1] is the fitted
    // value at the first timestamp (x = t - t0 origin shift in the code),
    // i.e. 10.0 here, not the y-intercept at t = 0.
    assert!((fit.params[0] - 0.01).abs() < 1e-9);
    assert!((fit.params[1] - 10.0).abs() < 1e-9);
}

#[test]
fn anomaly_detection_theorem_correctness() {
    let ts = TimeSeries::from_tiles(&[(1, 10.0), (2, 20.0), (3, 30.0), (4, 40.0), (5, 50.0)]);
    let anomalies = detect_anomalies(&ts, 1.2).unwrap();
    // mean = 30, deviations = [-20, -10, 0, 10, 20]
    // rms = sqrt((400 + 100 + 0 + 100 + 400) / 4) = sqrt(1000 / 4) = sqrt(250) ≈ 15.81
    // scores = [20/15.81, 10/15.81, 0, 10/15.81, 20/15.81] ≈ [1.26, 0.63, 0, 0.63, 1.26]
    // threshold = 1.2, so only first and last are anomalies
    assert!(anomalies[0].is_anomaly);
    assert!(!anomalies[1].is_anomaly);
    assert!(!anomalies[2].is_anomaly);
    assert!(!anomalies[3].is_anomaly);
    assert!(anomalies[4].is_anomaly);
}

#[test]
fn moving_average_window_boundaries() {
    let ts = TimeSeries::from_tiles(&[(1, 10.0), (2, 20.0), (3, 30.0)]);
    // window = 1 should equal naive prediction
    let p1 = moving_average_predict(&ts, 1, 1).unwrap();
    let p2 = naive_predict(&ts, 1).unwrap();
    assert!((p1.value - p2.value).abs() < 1e-9);
    // window = 3 should equal mean of all values
    let p3 = moving_average_predict(&ts, 3, 1).unwrap();
    assert!((p3.value - 20.0).abs() < 1e-9);
}

#[test]
fn exponential_smoothing_alpha_boundaries() {
    let ts = TimeSeries::from_tiles(&[(1, 10.0), (2, 20.0), (3, 30.0)]);
    // alpha = 0 should give first value
    let p1 = exponential_smoothing_predict(&ts, 0.0, 1).unwrap();
    assert!((p1.value - 10.0).abs() < 1e-9);
    // alpha = 1 should give last value
    let p2 = exponential_smoothing_predict(&ts, 1.0, 1).unwrap();
    assert!((p2.value - 30.0).abs() < 1e-9);
}

#[test]
fn linear_regression_monotonicity() {
    let ts = TimeSeries::from_tiles(&[(1000, 10.0), (2000, 20.0), (3000, 30.0)]);
    let fit = linear_regression_fit(&ts).unwrap();
    // slope should be positive for increasing data
    assert!(fit.params[0] > 0.0);
    // intercept should be positive for positive data
    assert!(fit.params[1] > 0.0);
}

#[test]
fn anomaly_detection_bounds() {
    let ts = TimeSeries::from_tiles(&[(1, 10.0), (2, 20.0), (3, 30.0)]);
    let anomalies = detect_anomalies(&ts, 1.0).unwrap();
    // All scores should be finite
    assert!(anomalies.iter().all(|a| a.score.is_finite()));
    // No score should exceed (n-1)/sqrt(n) = 2/sqrt(3) ≈ 1.15
    assert!(anomalies.iter().all(|a| a.score <= 1.15));
}

#[test]
fn empty_series_invariants() {
    let empty = TimeSeries {
        values: vec![],
        timestamps: vec![],
    };
    assert_eq!(
        naive_predict(&empty, 1).unwrap_err(),
        PredictError::TooFewValues
    );
    assert_eq!(
        moving_average_predict(&empty, 1, 1).unwrap_err(),
        PredictError::TooFewValues
    );
    assert_eq!(
        exponential_smoothing_predict(&empty, 0.5, 1).unwrap_err(),
        PredictError::TooFewValues
    );
    assert_eq!(
        linear_regression_fit(&empty).unwrap_err(),
        PredictError::TooFewValues
    );
    assert_eq!(
        detect_anomalies(&empty, 1.0).unwrap_err(),
        PredictError::TooFewValues
    );
}

#[test]
fn constant_series_invariants() {
    let ts = TimeSeries::from_tiles(&[(1, 5.0), (2, 5.0), (3, 5.0)]);
    let p1 = naive_predict(&ts, 1).unwrap();
    let p2 = moving_average_predict(&ts, 2, 1).unwrap();
    let p3 = exponential_smoothing_predict(&ts, 0.5, 1).unwrap();
    assert!((p1.value - 5.0).abs() < 1e-9);
    assert!((p2.value - 5.0).abs() < 1e-9);
    assert!((p3.value - 5.0).abs() < 1e-9);
    let anomalies = detect_anomalies(&ts, 1.0).unwrap();
    assert!(anomalies.iter().all(|a| !a.is_anomaly));
}
