"""Reproduce the report's numbers:  python run_experiments.py --source india --region INDIA --csv demand.csv
Writes results/ with leaderboard, hold-out table over many origins, and a PNG figure."""
import argparse, os
import numpy as np, pandas as pd
from config import REGIONS
from data import india_history, synthetic_data
from engine import EngineConfig, ForecastEngine

ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["india", "synthetic"], default="synthetic")
ap.add_argument("--region", default="INDIA", choices=list(REGIONS)); ap.add_argument("--csv")
ap.add_argument("--days", type=int, default=540); ap.add_argument("--horizon", type=int, default=48)
ap.add_argument("--origins", type=int, default=8, help="number of rolling hold-out origins")
ap.add_argument("--fast", action="store_true")
a = ap.parse_args()
os.makedirs("results", exist_ok=True)
tz = REGIONS[a.region]["tz"]
if a.source == "india":
    if not a.csv: ap.error('--csv required for India data')
    df = india_history(a.csv, a.region, a.days)
else:
    df = synthetic_data(days=a.days, future_h=0, tz=tz)
H = a.horizon
cfg = EngineConfig(horizon=H, train_days=a.days, fast=a.fast, tz=tz)
rows = []
for i in range(a.origins):
    cut = len(df) - H - i * 96                       # origins 4 days apart -> different weekdays/weather
    if cut < 60*24: raise ValueError("Insufficient history for requested origins")
    tr, te = df.iloc[:cut], df.iloc[cut:cut + H]
    eng = ForecastEngine(cfg).fit(tr)
    fc = eng.predict(te["temp"]); y = te["demand"].values
    naive = eng.hist["demand"].values[-168:][np.arange(H) % 168]
    best_single = eng.fitted[0][2].forecast(eng.Fh, eng.yh, __import__("features").build_features(pd.concat([eng.hist["temp"], te["temp"]]), tz).iloc[-H:])
    mape = lambda p: np.mean(np.abs(y - p) / y) * 100
    rows.append(dict(origin=te.index[0], ens=mape(fc["forecast"].values), best_single=mape(best_single),
                     naive168=mape(naive), coverage=np.mean((y >= fc["lower"]) & (y <= fc["upper"])) * 100,
                     winner=eng.leaderboard.iloc[0]["model"]))
    print(rows[-1])
R = pd.DataFrame(rows); R.to_csv("results/holdout_origins.csv", index=False)
eng.leaderboard.to_csv("results/leaderboard_last_origin.csv")
print(R[["ens", "best_single", "naive168", "coverage"]].mean().round(2))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ax = R[["ens", "best_single", "naive168"]].mean().plot.bar(title=f"Mean {H}h-ahead MAPE (%) over {a.origins} origins")
plt.tight_layout(); plt.savefig("results/mape_comparison.png", dpi=150)
