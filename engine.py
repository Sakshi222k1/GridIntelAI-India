"""Forecast engine: model tournament (rolling-origin CV) -> weighted ensemble -> conformal intervals."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

from data import clean_demand
from features import build_features
from models import build_candidates


@dataclass
class EngineConfig:
    horizon: int = 48
    n_folds: int = 5
    step: int = 48            # hours between CV origins
    train_days: int = 365
    top_k: int = 5
    coverage: float = 0.90
    fast: bool = False
    tz: str = "UTC"
    calibration_folds: int = 8


class ForecastEngine:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg

    # ------------------------------------------------------------------ fit
    def fit(self, hist: pd.DataFrame, progress=None):
        cfg, H = self.cfg, self.cfg.horizon
        hist = hist.copy()
        if not isinstance(hist.index, pd.DatetimeIndex) or hist.index.tz is None:
            raise ValueError('Timezone-aware hourly index required')
        if hist.index.has_duplicates or not (hist.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
            raise ValueError('History must be consecutive hourly observations')
        if not np.isfinite(hist[['demand','temp']]).all().all() or (hist.demand <= 0).any():
            raise ValueError('History must contain finite weather and positive demand')
        self.hist = hist
        F = build_features(hist["temp"], cfg.tz)
        y = hist["demand"]
        n, train_h = len(y), cfg.train_days * 24
        stride = max(H, cfg.step)
        cal = [n - H - i * stride for i in range(cfg.calibration_folds)]
        folds = [min(cal) - H - i * stride for i in range(cfg.n_folds)]
        folds = [p for p in folds if p >= 24 * 45]
        if len(folds) < 2:
            raise ValueError("Not enough history for rolling-origin evaluation (need >= ~60 days).")
        cands = build_candidates(cfg.fast)
        self.n_candidates = len(cands)
        preds = {name: [] for name, _ in cands}
        actual = []
        total = len(folds) * len(cands)
        done = 0
        for p0 in folds:
            s = max(0, p0 - train_h)
            Ftr, ytr, Fte = F.iloc[s:p0], y.iloc[s:p0], F.iloc[p0:p0 + H]
            actual.append(y.iloc[p0:p0 + H].values)
            for name, fac in cands:
                try:
                    yhat = fac().fit(Ftr, ytr).forecast(Ftr, ytr, Fte)
                except Exception:
                    yhat = np.full(H, np.nan)
                preds[name].append(yhat)
                done += 1
                if progress and done % 10 == 0:
                    progress(done / total, f"Tournament: {done}/{total} model fits")
        A = np.array(actual)                                  # (folds, H)
        rows = []
        for name, _ in cands:
            P = np.array(preds[name])
            if not np.isfinite(P).all(): continue
            e = A - P
            rows.append(dict(model=name, family=name.split("(")[0],
                             MAE=np.nanmean(np.abs(e)), RMSE=np.sqrt(np.nanmean(e ** 2)),
                             MAPE=np.nanmean(np.abs(e) / A) * 100))
        lb = pd.DataFrame(rows).dropna().sort_values("MAE").reset_index(drop=True)
        naive = lb.loc[lb.model == "SeasonalNaive(168h)", "MAE"].iloc[0]
        lb["skill_vs_naive_%"] = (1 - lb["MAE"] / naive) * 100
        lb.index = lb.index + 1
        self.leaderboard = lb

        # ensemble of top-k non-baseline models, inverse-MSE weights
        pool = lb[~lb.model.str.startswith("SeasonalNaive")].head(cfg.top_k)
        w = 1.0 / np.maximum(pool["RMSE"].values, 1e-8) ** 2
        w = w / w.sum()
        self.members = list(zip(pool["model"], w))
        fac = dict(cands)
        P_ens = sum(wi * np.array(preds[m]) for m, wi in self.members)
        E = A - P_ens                                          # signed CV errors of the ensemble
        self.cv_actual, self.cv_ens = A, P_ens
        # Later, disjoint calibration windows; selection never sees their targets.
        errors = []
        for j, p0 in enumerate(sorted(cal)):
            s = max(0, p0 - train_h)
            Ftr, ytr, Fte = F.iloc[s:p0], y.iloc[s:p0], F.iloc[p0:p0+H]
            pred = sum(wi * fac[m]().fit(Ftr, ytr).forecast(Ftr, ytr, Fte) for m, wi in self.members)
            errors.append(y.iloc[p0:p0+H].values - pred)
        self._conformal(np.array(errors))
        self.calibration_count = len(errors)
        # refit members on the most recent window
        Ftr, ytr = F.iloc[-train_h:], y.iloc[-train_h:]
        self.fitted = [(m, wi, fac[m]().fit(Ftr, ytr)) for m, wi in self.members]
        self.Fh, self.yh = Ftr, ytr
        return self

    def _conformal(self, E: np.ndarray):
        """Split-conformal style bands by horizon bucket (signed, so asymmetric errors are respected)."""
        H, a = self.cfg.horizon, 1 - self.cfg.coverage
        bw = 12 if H <= 72 else 24
        lo, hi = np.zeros(H), np.zeros(H)
        for b0 in range(0, H, bw):
            e = np.abs(E[:, b0:b0 + bw].ravel())
            n = len(e)
            rank = min(n, int(np.ceil((n + 1) * (1 - a))))
            q = np.sort(e)[rank - 1]
            ql, qh = -q, q
            lo[b0:b0 + bw], hi[b0:b0 + bw] = ql, qh
        self.lo_off, self.hi_off = lo, hi

    # ------------------------------------------------------------------ predict
    def future_index(self) -> pd.DatetimeIndex:
        return pd.date_range(self.hist.index[-1] + pd.Timedelta(hours=1), periods=self.cfg.horizon, freq="h")

    def predict(self, future_temp: pd.Series) -> pd.DataFrame:
        H = self.cfg.horizon
        idx = self.future_index()
        ft = future_temp.reindex(idx)
        if not np.isfinite(ft).all():
            raise ValueError('Complete future temperature required; no silent weather substitution')
        Fall = build_features(pd.concat([self.hist["temp"], ft]), self.cfg.tz)
        Fh, Ff = Fall.iloc[:len(self.hist)].iloc[-self.cfg.train_days * 24:], Fall.iloc[-H:]
        yh = self.hist["demand"].iloc[-self.cfg.train_days * 24:]
        out = pd.DataFrame(index=idx)
        ens = np.zeros(H)
        for name, w, m in self.fitted:
            p = m.forecast(Fh, yh, Ff)
            out[name] = p
            ens += w * p
        out["forecast"] = ens
        out["lower"] = ens + self.lo_off
        out["upper"] = ens + self.hi_off
        out["temp"] = ft.values
        return out


# ---------------------------------------------------------------------- hold-out evaluation
def holdout_eval(df: pd.DataFrame, cfg: EngineConfig, progress=None):
    """Genuine out-of-sample test: hide the last H hours, run the full pipeline, compare with truth.
    (Uses observed temperature for the hold-out window, i.e. a 'perfect weather forecast' assumption.)"""
    H = cfg.horizon
    train, test = df.iloc[:-H], df.iloc[-H:]
    eng = ForecastEngine(cfg).fit(train, progress)
    fc = eng.predict(test["temp"])
    y = test["demand"].reindex(fc.index)
    naive = eng.hist["demand"].values[-168:][np.arange(H) % 168]
    def m(p):
        return dict(MAE=float(np.mean(np.abs(y.values - p))), MAPE=float(np.mean(np.abs(y.values - p) / y.values) * 100))
    res = pd.DataFrame({"Ensemble (this app)": m(fc["forecast"].values), "Seasonal naive (168h)": m(naive)}).T
    best = eng.members[0][0]
    res.loc["Best selected individual"] = m(fc[best].values)
    cover = float(np.mean((y.values >= fc["lower"].values) & (y.values <= fc["upper"].values)) * 100)
    out = fc.copy(); out["actual"] = y.values
    return res, cover, out, eng


def multi_eval(df, cfg, progress=None):
    rows = []
    for days in (90, 60, 30, 0):
        subset = df.iloc[:len(df)-days*24] if days else df
        res, cover, out, _ = holdout_eval(subset, cfg, progress)
        rows.append(dict(start=str(out.index[0].tz_convert(cfg.tz)), MAE=res.iloc[0].MAE, MAPE=res.iloc[0].MAPE, baseline_MAPE=res.iloc[1].MAPE, individual_MAPE=res.iloc[2].MAPE, coverage=cover, peak_error_MW=out.forecast.max()-out.actual.max()))
    return pd.DataFrame(rows)
