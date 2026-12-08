"""Data access: Indian hourly demand, Open-Meteo temperature, and a synthetic demo generator."""
from __future__ import annotations
import numpy as np
import pandas as pd
import requests

OM_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OM_FORECAST = "https://api.open-meteo.com/v1/forecast"


def load_india(file):
    """CSV: timestamp (IST if naive), demand_mw, optional temp. Hourly interval starts."""
    df = pd.read_csv(file)
    if not {'timestamp','demand_mw'} <= set(df):
        raise ValueError('CSV must contain timestamp and demand_mw; optional temp (C).')
    idx = pd.DatetimeIndex(pd.to_datetime(df.timestamp, errors='raise'))
    if idx.tz is None: idx = idx.tz_localize('Asia/Kolkata')
    idx = idx.tz_convert('UTC')
    out = pd.DataFrame({'demand':pd.to_numeric(df.demand_mw, errors='raise').values}, index=idx)
    if 'temp' in df: out['temp'] = pd.to_numeric(df.temp, errors='raise').values
    out = out.sort_index()
    if out.index.has_duplicates or not (out.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError('Demand must have unique consecutive hourly timestamps; repair gaps at source.')
    if not np.isfinite(out.demand).all() or (out.demand <= 0).any(): raise ValueError('Demand must be finite and positive.')
    return out


def india_history(file, region, days):
    from config import REGIONS, INDIA_WEATHER_CITIES
    df = load_india(file).iloc[-days*24:].copy()
    if df.empty:
        raise ValueError("Empty demand CSV.")
    if region == 'INDIA':
        # Deliberately replace any supplied single-city temperature.
        cities = INDIA_WEATHER_CITIES
    elif 'temp' in df:
        if not np.isfinite(df.temp).all():
            raise ValueError('Missing weather in supplied CSV.')
        return df
    else:
        r = REGIONS[region]
        cities = {region: (r['lat'], r['lon'])}
    df['temp'] = historical_composite(df.index, cities)
    return df


def historical_composite(index, cities):
    """Fetch observed hourly temperatures, align to demand timestamps, average cities."""
    from pathlib import Path
    import hashlib
    import json
    start = index[0].floor('h')
    end = index[-1].ceil('h')
    if end > pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=7):
        raise ValueError('Historical replay requires weather at least seven days old.')
    cache = Path(__file__).resolve().parent / 'weather_cache_v2'
    cache.mkdir(exist_ok=True)
    series = []
    for name, (lat, lon) in cities.items():
        params = dict(latitude=lat, longitude=lon, hourly='temperature_2m',
                      timezone='UTC', start_date=start.strftime('%Y-%m-%d'),
                      end_date=end.strftime('%Y-%m-%d'))
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:24]
        path = cache / (key + '.json')
        try:
            if path.exists():
                js = json.loads(path.read_text(encoding='utf-8'))
            else:
                r = requests.get(OM_ARCHIVE, params=params, timeout=120)
                r.raise_for_status()
                js = r.json()
            w = _om_to_series(js).sort_index()
            if w.index.has_duplicates:
                raise ValueError('Duplicate weather timestamps')
            required = pd.date_range(start, end, freq='h')
            w = w.reindex(required)
            if not np.isfinite(w).all():
                raise ValueError('Incomplete hourly weather data')
            aligned = w.reindex(w.index.union(index)).interpolate(method='time', limit_area='inside').reindex(index)
            if not np.isfinite(aligned).all():
                raise ValueError('Incomplete aligned weather data')
            if not path.exists():
                path.write_text(json.dumps(js), encoding='utf-8')
            series.append(aligned.rename(name))
        except Exception as exc:
            raise ValueError(f'Weather retrieval failed for {name}: {exc}. Retry later; no city is silently omitted.') from exc
    return pd.concat(series, axis=1).mean(axis=1, skipna=False).rename('temp')

# ----------------------------------------------------------------------------- Weather
def _om_to_series(js: dict) -> pd.Series:
    t = pd.to_datetime(js["hourly"]["time"], utc=True)
    return pd.Series(js["hourly"]["temperature_2m"], index=t, dtype=float)


def fetch_weather(lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp, horizon_h: int = 168) -> pd.Series:
    """Hourly 2 m temperature (deg C), UTC. Reanalysis archive for the past + NWP forecast for the future."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    arch_end = min(end, now - pd.Timedelta(days=7))
    parts = []
    if arch_end > start:
        r = requests.get(OM_ARCHIVE, params=dict(
            latitude=lat, longitude=lon, hourly="temperature_2m", timezone="UTC",
            start_date=start.strftime("%Y-%m-%d"), end_date=arch_end.strftime("%Y-%m-%d")), timeout=60)
        r.raise_for_status()
        parts.append(_om_to_series(r.json()))
    r = requests.get(OM_FORECAST, params=dict(
        latitude=lat, longitude=lon, hourly="temperature_2m", timezone="UTC",
        past_days=14, forecast_days=max(2, int(np.ceil(horizon_h / 24)) + 1)), timeout=60)
    r.raise_for_status()
    parts.append(_om_to_series(r.json()))
    s = parts[0]
    for p in parts[1:]:
        s = s.combine_first(p)
    return s.sort_index().asfreq("h")


# ----------------------------------------------------------------------------- Cleaning
def clean_demand(s: pd.Series) -> pd.Series:
    """Remove non-positive values and gross spikes (if present), then interpolate short gaps."""
    s = s.copy().astype(float)
    s[s <= 0] = np.nan
    med = s.rolling(24 * 7, min_periods=24, center=True).median()
    ratio = s / med
    s[(ratio < 0.5) | (ratio > 2.0)] = np.nan
    s = s.interpolate(limit=12)
    return s


# ----------------------------------------------------------------------------- Synthetic demo
def synthetic_data(days: int = 500, future_h: int = 168, tz: str = "Asia/Kolkata", seed: int = 7) -> pd.DataFrame:
    """Realistic synthetic hourly load + temperature for offline demos/tests.
    Returns frame with 'demand' and 'temp' over history + future_h (truth kept for back-testing)."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(hours=future_h)
    idx = pd.date_range(end=end, periods=days * 24 + future_h, freq="h", tz="UTC")
    loc = idx.tz_convert(tz)
    doy, hr, dow = loc.dayofyear.values, loc.hour.values, loc.dayofweek.values
    n = len(idx)
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.97 * ar[i - 1] + rng.normal(0, 0.9)
    temp = 25 + 8 * np.sin(2 * np.pi * (doy - 110) / 365.25) + 5 * np.sin(2 * np.pi * (hr - 9) / 24) + ar
    hdd, cdd = np.maximum(16 - temp, 0), np.maximum(temp - 22, 0)
    prof = 1 + 0.18 * np.sin(2 * np.pi * (hr - 9) / 24) + 0.07 * np.sin(4 * np.pi * (hr - 6) / 24)
    wk = np.where(dow >= 5, 0.92, 1.0)
    base = 150000 * prof * wk
    thermal = (450 * hdd + 650 * cdd * (1 + 0.4 * np.sin(2 * np.pi * (hr - 10) / 24))) * wk
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.8 * noise[i - 1] + rng.normal(0, 0.012)
    demand = (base + thermal) * (1 + noise)
    return pd.DataFrame({"demand": demand, "temp": temp}, index=idx)
