"""Download, clean and window the hourly demand data.

Source: EIA Form 930 as redistributed by the PUDL project (CC-BY-4.0), pinned release.
`python src/data.py` rebuilds data/demand.csv from the public bucket.
"""
import sys, urllib.request, tempfile, os
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "demand.csv"
URL = ("https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/v2026.12.0/"
       "core_eia930__hourly_operations.parquet")
REGIONS = {"ISNE": "America/New_York", "ERCO": "America/Chicago"}
START, END = "2021-10-01", "2026-12-01"          # UTC, hour-ending
H = 24                                           # forecast horizon (hours)
# split boundaries in UTC; four consecutive blocks of full years
SPLITS = {"train": ("2021-12-01", "2023-12-01"), "val": ("2023-12-01", "2024-12-01"),
          "cal": ("2024-12-01", "2025-12-01"), "test": ("2025-12-01", "2026-12-01")}
LAGS = [24, 25, 26, 47, 48, 72, 96, 120, 144, 336]


def build(src=None):
    if src is None:
        src = os.path.join(tempfile.mkdtemp(), "ops.parquet")
        urllib.request.urlretrieve(URL, src)
    cols = ["balancing_authority_code_eia", "datetime_utc", "demand_reported_mwh",
            "demand_adjusted_mwh", "demand_forecast_mwh"]
    d = pd.read_parquet(src, columns=cols, filters=[(cols[0], "in", list(REGIONS))])
    d = d[(d.datetime_utc >= START) & (d.datetime_utc < END)]
    d = d.rename(columns={cols[0]: "region"}).sort_values(["region", "datetime_utc"])
    d.to_csv(CSV, index=False)


def clean(region):
    """Return an hourly frame with a causal fill of missing or implausible demand.

    An hour is implausible if it is missing, non-positive, or differs from the median of
    the 24 h before it by more than a factor of 2.5. It is filled from 168 h earlier.
    Filled target hours are flagged and never scored.
    """
    d = pd.read_csv(CSV, parse_dates=["datetime_utc"])
    d = d[d.region == region].set_index("datetime_utc")
    d = d.reindex(pd.date_range(START, END, freq="h", inclusive="left"))
    y = d.demand_reported_mwh.astype(float).copy()
    med = y.shift(1).rolling(24, min_periods=6).median()
    bad = y.isna() | (y <= 0) | (y > 2.5 * med) | (y < med / 2.5)
    v = y.where(~bad).to_numpy().copy()
    for i in np.where(np.isnan(v))[0]:
        if i >= 168:
            v[i] = v[i - 168]
    return pd.DataFrame({"y": v, "bad": bad.to_numpy(),
                         "operator": d.demand_forecast_mwh.to_numpy(dtype=float)}, index=d.index)


def calendar(index, tz):
    loc = (index - pd.Timedelta(hours=1)).tz_localize("UTC").tz_convert(tz)  # hour-beginning
    hol = USFederalHolidayCalendar().holidays("2021-01-01", "2027-01-31")
    day = loc.tz_localize(None).normalize()
    h, w, a = 2*np.pi*loc.hour/24, 2*np.pi*loc.dayofweek/7, 2*np.pi*loc.dayofyear/365.25
    c = np.column_stack([np.sin(h), np.cos(h), np.sin(2*h), np.cos(2*h), np.sin(w), np.cos(w),
                         np.sin(a), np.cos(a), loc.dayofweek >= 5, day.isin(hol)]).astype(float)
    return c, loc


def make(region, y=None, seq_len=168):
    """Features for target hour t use demand no later than t-24. Models predict
    (y_t - y_{t-168}) / s, with s and all feature scalers estimated on training rows only."""
    f = clean(region)
    if y is None:
        y = f.y.to_numpy()
    s = pd.Series(y)
    base = s.shift(168)
    X = [s.shift(k) - base for k in LAGS]
    X += [s.shift(H).rolling(24).mean() - base, s.shift(H).rolling(168).mean() - base, base]
    cal, loc = calendar(f.index, REGIONS[region])
    X = np.column_stack([np.column_stack(X), cal])
    masks = {}
    for k, (a, b) in SPLITS.items():
        m = np.asarray((f.index >= a) & (f.index < b))
        if k != "test":                          # purge the last H targets of each block
            m &= np.asarray(f.index < pd.Timestamp(b) - pd.Timedelta(hours=H))
        masks[k] = m & ~f.bad.to_numpy() & ~np.isnan(X).any(1) & ~np.isnan(base.to_numpy())
    return dict(X=X, y=y, base=base.to_numpy(), cal=cal, loc=loc, masks=masks, index=f.index,
                operator=f.operator.to_numpy(), bad=f.bad.to_numpy(), seq_len=seq_len)


def fit_scale(d):
    tr = d["masks"]["train"]
    r = d["y"][tr] - d["base"][tr]
    n = len(LAGS) + 3
    mu, sd = d["X"][tr].mean(0), d["X"][tr].std(0)
    mu[n:], sd[n:] = 0, 1                        # calendar terms are already bounded
    return dict(mu=mu, sd=sd, s=r.std())


def sequences(d, idx, sc):
    """Demand from t-191 to t-24, minus the weekly anchor; shape (n, 168, 1)."""
    off = np.arange(-(H + d["seq_len"] - 1), -H + 1)
    return ((d["y"][idx[:, None] + off] - d["base"][idx][:, None]) / sc["s"])[..., None]


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else None)
    rows = []
    for r in REGIONS:
        d = make(r)
        for k, m in d["masks"].items():
            a, b = SPLITS[k]
            w = np.asarray((d["index"] >= a) & (d["index"] < b))
            rows.append(dict(region=r, split=k, start=a, end_exclusive=b, hours=int(w.sum()),
                             used=int(m.sum()), flagged=int(d["bad"][w].sum()),
                             mean_mw=d["y"][m].mean(), sd_mw=d["y"][m].std(),
                             min_mw=d["y"][m].min(), max_mw=d["y"][m].max()))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results" / "data_summary.csv", index=False)
    print(t.to_string())
