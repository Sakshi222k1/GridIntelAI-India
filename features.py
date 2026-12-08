"""Feature engineering: weather + calendar + Fourier terms (no demand lags -> valid for any horizon)."""
from __future__ import annotations
import numpy as np
import pandas as pd
try:
    import holidays
except ImportError:
    holidays = None


def build_features(temp: pd.Series, tz: str) -> pd.DataFrame:
    idx = temp.index
    loc = idx.tz_convert(tz)
    F = pd.DataFrame(index=idx)
    # Forward-fill first to prevent future-to-past leakage across CV boundaries, then backfill leading NaNs
    F["T"] = temp.ffill().bfill().values
    F["T_mean24"] = F["T"].rolling(24, min_periods=1).mean()
    F["T_lag3"] = F["T"].shift(3).bfill()
    F["hour"] = loc.hour.values
    F["dow"] = loc.dayofweek.values
    F["doy"] = loc.dayofyear.values
    F["weekend"] = (F["dow"] >= 5).astype(int)
    hol = holidays.country_holidays("IN", years=range(loc.min().year, loc.max().year + 1)) if holidays else {pd.Timestamp(year=y,month=m,day=d).date() for y in range(loc.min().year, loc.max().year+1) for m,d in [(1,26),(8,15),(10,2)]}
    F["holiday"] = np.array([int(d in hol) for d in loc.date])
    h = loc.hour.values.astype(float)
    wk = (loc.dayofweek.values * 24 + loc.hour.values).astype(float)
    yr = loc.dayofyear.values / 365.25
    for k in range(1, 7):
        F[f"d_sin{k}"], F[f"d_cos{k}"] = np.sin(2 * np.pi * k * h / 24), np.cos(2 * np.pi * k * h / 24)
    for k in range(1, 4):
        F[f"w_sin{k}"], F[f"w_cos{k}"] = np.sin(2 * np.pi * k * wk / 168), np.cos(2 * np.pi * k * wk / 168)
        F[f"y_sin{k}"], F[f"y_cos{k}"] = np.sin(2 * np.pi * k * yr), np.cos(2 * np.pi * k * yr)
    return F


def fourier_cols(k_day: int, k_week: int = 2, k_year: int = 2) -> list[str]:
    cols = []
    for p, k in (("d", k_day), ("w", k_week), ("y", k_year)):
        for j in range(1, k + 1):
            cols += [f"{p}_sin{j}", f"{p}_cos{j}"]
    return cols
