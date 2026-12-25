"""Rebuild the README plots from the two cleaned rides."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import r2_score

out = Path(__file__).resolve().parent


def ride(path):
    df = pd.read_csv(out.parent / path)
    load = df["Engine RPM (rpm)"] * df["Intake manifold absolute pressure (psi)"]
    return sm.add_constant(load), df["Calculated instant fuel rate (L/h)"].to_numpy()


x, y = ride("eco_1_2026-07-28_cleaned.csv")
split = int(len(y) * 0.8)
model = sm.OLS(y[:split], x.iloc[:split]).fit()
x2, actual = ride("test/eco_2_2026-07-28_cleaned.csv")
pred = model.predict(x2).to_numpy()
navy, teal, orange = "#15334f", "#007f79", "#ca4e17"
plt.rcParams.update({"font.size": 12, "text.color": navy, "axes.labelcolor": navy,
                     "xtick.color": navy, "ytick.color": navy, "axes.edgecolor": "#bccbd5",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "grid.color": "#e1e9ef"})

fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
samples = np.arange(1, len(actual) + 1)
ax.grid(axis="y")
ax.plot(samples, actual, color=navy, lw=2, label="Calculated from telemetry")
ax.plot(samples, pred, color=orange, lw=2, ls="--", label="OLS prediction")
ax.set(xlim=(1, len(actual)), xlabel="Second ride · sample in recording order",
       ylabel="Fuel rate (L/h)")
ax.set_ylim(bottom=0)
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
fig.savefig(out / "second-ride.png", dpi=180)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", sharey=True)
for ax, title, obs, fit, color in [
    (axes[0], "First ride · holdout", y[split:], model.predict(x.iloc[split:]).to_numpy(), teal),
    (axes[1], "Second ride", actual, pred, orange),
]:
    err = fit - obs
    print(title, len(obs), r2_score(obs, fit), np.sqrt(np.mean(err**2)), np.mean(abs(err)),
          obs.max(), fit.max(), err.min(), err.max())
    ax.grid()
    ax.axline((0, 0), slope=1, ls="--", color=navy, lw=1.4)
    ax.scatter(obs, fit, s=50, color=color, alpha=.8, edgecolor="white")
    ax.set_title(f"{title}  ·  R² {r2_score(obs, fit):.3f}", weight="bold", pad=12)
    ax.set(xlim=(0, 2.1), ylim=(0, 2.1), xlabel="Calculated fuel rate (L/h)")
axes[0].set_ylabel("Predicted fuel rate (L/h)")
fig.savefig(out / "agreement.png", dpi=180)
