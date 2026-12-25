# Ride Signature

Estimate fuel consumption (L/h) and mileage (km/L) from OBD-II ride data. The [notebook](instant_fuel_rate_prediction_ols.ipynb) fits an ordinary least squares model using engine RPM × intake manifold pressure.

## How well does it track a new ride?

![Calculated and predicted fuel rates across 91 samples on the second ride. Predictions follow most changes but fall short at several peaks.](docs/second-ride.png)

On the second ride, the **mean absolute error was 0.122 L/h**. The model tracked most rises and falls but underestimated several peaks by up to **0.41 L/h**.

## Predicted vs. calculated fuel rate

![Predictions against calculated fuel rates. R² is 0.887 on the first ride holdout and 0.844 on the second ride.](docs/agreement.png)

Each dot represents one sample. Dots below the dashed line indicate underestimates. Both plots use the same scale.

| Dataset | Rows | R² | RMSE (L/h) | MAE (L/h) |
| --- | ---: | ---: | ---: | ---: |
| Training · first 80% of `eco_1` | 73 | 0.722 | 0.218 | 0.136 |
| Holdout · final 20% of `eco_1` | 19 | 0.887 | 0.124 | 0.096 |
| Second ride · `eco_2` | 91 | 0.844 | 0.159 | 0.122 |

The model trained on the first 73 samples of `eco_1`. Scores measure agreement with calculated telemetry across two rides. Accuracy on other vehicles remains untested.

## Quick start

```bash
git clone https://github.com/jangid-ankit/ride_signature.git
cd ride_signature
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab instant_fuel_rate_prediction_ols.ipynb
```

Select **Run → Run All Cells** for preprocessing, residual diagnostics, mileage estimates, and riding-state analysis.

To regenerate the charts from the [first ride](eco_1_2026-07-28_cleaned.csv) and [second ride](test/eco_2_2026-07-28_cleaned.csv), run `python docs/plot_results.py` from the repository root.
