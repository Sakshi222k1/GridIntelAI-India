"""Candidate forecasting models, including the novel TAHR model.

TAHR = Thermal-Anchored Hybrid Regressor (see report, Section 4):
  1. Piecewise-linear *thermal response* (heating/cooling degree terms with learnable balance points),
     whose slope varies by time-of-day block  -> captures when and how strongly people heat/cool.
  2. Ridge-regularised multi-seasonal Fourier calendar baseline (daily x weekend interaction).
  3. Gradient-boosted correction of the residual (non-linear leftovers: humidity-like effects, ramps).
  4. Residual anchoring: the recent forecast error is carried forward with exponential decay exp(-h/tau),
     so near-term forecasts inherit current "level shocks" while long-term forecasts revert to the structure.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import fourier_cols


class Model:
    name = "model"
    family = "base"

    def fit(self, F: pd.DataFrame, y: pd.Series):
        return self

    def forecast(self, Fh: pd.DataFrame, yh: pd.Series, Ff: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class SeasonalNaive(Model):
    family = "baseline"

    def __init__(self, period: int):
        self.period = period
        self.name = f"SeasonalNaive({period}h)"

    def forecast(self, Fh, yh, Ff):
        v = yh.values
        return np.array([v[-self.period + (h % self.period)] for h in range(len(Ff))], dtype=float)


class Regressor(Model):
    tau = 0.0

    def predict(self, F: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def forecast(self, Fh, yh, Ff):
        yhat = self.predict(Ff)
        if self.tau > 0:  # residual anchoring
            r = float(np.mean(yh.values[-24:] - self.predict(Fh.iloc[-24:])))
            yhat = yhat + r * np.exp(-np.arange(1, len(Ff) + 1) / self.tau)
        return yhat


class RidgeFourier(Regressor):
    family = "linear"

    def __init__(self, k_day=3, alpha=10.0, tau=0.0):
        self.k_day, self.alpha, self.tau = k_day, alpha, tau
        self.cols = fourier_cols(k_day) + ["T", "weekend", "holiday"]
        self.name = f"RidgeFourier(k={k_day},a={alpha:g},tau={tau:g})"

    def fit(self, F, y):
        self.m = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(F[self.cols].values, y.values)
        return self

    def predict(self, F):
        return self.m.predict(F[self.cols].values)


class HGB(Regressor):
    family = "boosting"
    COLS = ["hour", "dow", "doy", "T", "T_mean24", "T_lag3", "weekend", "holiday"]

    def __init__(self, depth=4, iters=200, lr=0.05, tau=0.0):
        self.depth, self.iters, self.lr, self.tau = depth, iters, lr, tau
        self.name = f"HGB(d={depth},n={iters},tau={tau:g})"

    def fit(self, F, y):
        self.m = HistGradientBoostingRegressor(max_depth=self.depth, max_iter=self.iters,
                                               learning_rate=self.lr, random_state=0).fit(F[self.COLS].values, y.values)
        return self

    def predict(self, F):
        return self.m.predict(F[self.COLS].values)


class TAHR(Regressor):
    family = "TAHR (novel)"
    N_BLOCKS = 6
    AUX = ["hour", "dow", "doy", "T", "T_mean24", "hdd", "cdd"]

    def __init__(self, bh=16.0, bc=22.0, k_day=4, alpha=10.0, use_gbm=True, tau=12.0, gbm_iter=120):
        self.bh, self.bc, self.k_day, self.alpha = bh, bc, k_day, alpha
        self.use_gbm, self.tau, self.gbm_iter = use_gbm, tau, gbm_iter
        self.four = fourier_cols(k_day)
        self.name = (f"TAHR(bh={bh:g},bc={bc:g},k={k_day},a={alpha:g},"
                     f"{'gbm' if use_gbm else 'lin'},tau={tau:g})")

    def _hdd_cdd(self, F):
        T = F["T"].values
        return np.maximum(self.bh - T, 0.0), np.maximum(T - self.bc, 0.0)

    def _design(self, F):
        hdd, cdd = self._hdd_cdd(F)
        blk = F["hour"].values // (24 // self.N_BLOCKS)
        wk = F["weekend"].values
        cols = [F[c].values for c in self.four]
        cols += [F["weekend"].values, F["holiday"].values, hdd, cdd]
        for b in range(self.N_BLOCKS):                       # time-of-day-specific thermal slopes
            m = (blk == b).astype(float)
            cols += [hdd * m, cdd * m]
        for c in self.four[:4]:                              # weekday/weekend shape difference
            cols.append(F[c].values * wk)
        return np.column_stack(cols)

    def fit(self, F, y):
        X = self._design(F)
        self.lin = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(X, y.values)
        if self.use_gbm:
            r = y.values - self.lin.predict(X)
            A = F.copy()
            A["hdd"], A["cdd"] = self._hdd_cdd(F)
            self.gbm = HistGradientBoostingRegressor(max_depth=3, max_iter=self.gbm_iter, learning_rate=0.05,
                                                     l2_regularization=1.0, random_state=0).fit(A[self.AUX].values, r)
        return self

    def predict(self, F):
        out = self.lin.predict(self._design(F))
        if self.use_gbm:
            A = F.copy()
            A["hdd"], A["cdd"] = self._hdd_cdd(F)
            out = out + self.gbm.predict(A[self.AUX].values)
        return out


def build_candidates(fast: bool = False):
    """Returns list of (name, factory). Full grid = 100+ candidates (the 'tournament')."""
    C = []
    for p in (24, 168):
        m = SeasonalNaive(p); C.append((m.name, lambda p=p: SeasonalNaive(p)))
    if fast:
        grid = dict(bh=(16, 20), bc=(26,), k=(4,), a=(10,), gbm=(False, True), tau=(0, 12))
        rk, ra, rt, hd, hi = (4,), (10,), (0, 12), (4,), (150,)
    else:
        grid = dict(bh=(14, 18), bc=(24, 28, 30), k=(3, 5), a=(1, 30), gbm=(False, True), tau=(0, 12))
        rk, ra, rt, hd, hi = (2, 4), (1, 30), (0, 12), (3, 5), (120, 250)
    for k in rk:
        for a in ra:
            for t in rt:
                m = RidgeFourier(k, a, t); C.append((m.name, lambda k=k, a=a, t=t: RidgeFourier(k, a, t)))
    for d in hd:
        for n in hi:
            for t in rt:
                m = HGB(d, n, 0.05, t); C.append((m.name, lambda d=d, n=n, t=t: HGB(d, n, 0.05, t)))
    for bh in grid["bh"]:
        for bc in grid["bc"]:
            for k in grid["k"]:
                for a in grid["a"]:
                    for g in grid["gbm"]:
                        for t in grid["tau"]:
                            m = TAHR(bh, bc, k, a, g, t)
                            C.append((m.name, lambda bh=bh, bc=bc, k=k, a=a, g=g, t=t: TAHR(bh, bc, k, a, g, t)))
    return C
