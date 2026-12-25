# Ride Signature

Ride Signature estimates instantaneous fuel consumption from OBD-II ride data. It uses engine speed and intake manifold pressure to predict fuel rate in liters per hour, then divides vehicle speed by the predicted rate to estimate fuel economy in km/L.

The [analysis notebook](instant_fuel_rate_prediction_ols.ipynb) walks through data cleaning, ordinary least squares (OLS) regression, diagnostic plots, and validation on a second ride.

## Results

On the second ride, the model's predictions differed from the calculated fuel rate by **0.122 L/h on average** in absolute terms.

| Dataset | Rows | R² | RMSE (L/h) | MAE (L/h) |
| --- | ---: | ---: | ---: | ---: |
| Training · first 80% of `eco_1` | 73 | 0.722 | 0.218 | 0.136 |
| Holdout · final 20% of `eco_1` | 19 | 0.887 | 0.124 | 0.096 |
| Second ride · `eco_2` | 91 | 0.844 | 0.159 | 0.122 |

These scores measure agreement with the telemetry's **calculated** fuel rate. The analysis covers two rides and does not establish accuracy across vehicles or driving conditions.

## Quick start

With Git and Python 3 installed, run the following from a macOS or Linux terminal.

```bash
git clone https://github.com/jangid-ankit/ride_signature.git
cd ride_signature
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab instant_fuel_rate_prediction_ols.ipynb
```

In JupyterLab, select **Run → Run All Cells**. Keep the notebook in the repository root so its relative paths resolve. Both input files are included.

## How the model works

1. Load [the first ride](raw_data/eco_1_2026-07-28.csv) starting at 32:16.2, when all sensors report data.
2. Average readings in three-second intervals, interpolate up to two consecutive missing values per column, and remove incomplete rows and speeds below 2 km/h.
3. Multiply engine speed (RPM) by manifold absolute pressure (MAP, in psi). Fit an OLS model using this single predictor and an intercept, preserving time order for the split.
4. Compare predictions with the held-out readings and [the cleaned second ride](test/eco_2_2026-07-28_cleaned.csv). Inspect residuals, normal Q–Q plots, and actual versus predicted fuel rates.

The fitted equation, rounded to the precision shown in the notebook, is

```text
Fuel rate (L/h) ≈ 0.0090 + 0.00006722 × RPM × MAP (psi)
```

## Other files

- [raw_data/](raw_data/) includes the original `eco_2` recording and two additional `aggr` rides. The notebook uses the cleaned copy of `eco_2` for validation and leaves the `aggr` rides unused.
- [Multiple regression exercise](mlr_model_evaluation%28coursera_exercise%29.py) is a separate example using the penguins dataset. It requires Seaborn, which is optional for the ride analysis.
