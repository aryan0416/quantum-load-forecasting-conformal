"""Turn saved predictions into every results table. Usage: python src/evaluate.py"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats
import data as D
import conformal as C

RES = D.ROOT / "results"
ALPHAS, GAMMA, GAMMAS = [0.1, 0.05], 0.005, [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
MAIN = ["snaive", "ridge", "gbm", "lstm", "mlp", "hybrid"]
ABL = ["hybrid_L1", "hybrid", "hybrid_L3", "hybrid_L4", "swap", "nocircuit"]


def read(region, suffix=""):
    p = pd.read_csv(RES / "predictions" / f"{region}{suffix}.csv.gz", parse_dates=["datetime_utc"])
    p["hour"] = ((p.datetime_utc - pd.Timestamp("2020-01-01")) // pd.Timedelta(hours=1)).astype(int)
    return p


def mase_scale(region):
    d = D.make(region); tr = d["masks"]["train"]
    return float(np.mean(np.abs(d["y"][tr] - d["base"][tr])))       # in-sample weekly naive MAE


def intervals(p, col, alpha, method, gamma=GAMMA, y=None, cal_col=None, test_mask=None):
    cal, te = p[p.split == "cal"], p[p.split == "test"]
    s = np.abs(cal.actual - cal[cal_col or col]).to_numpy()
    y = te.actual.to_numpy(); f = te[col].to_numpy()
    if method == "split":
        return y, f, C.split(s, alpha, len(y)), None, 0.0
    q, path, cap = C.aci(s, te.hour.to_numpy(), y, f, alpha, gamma)
    return y, f, q, path, cap


def nw_test(d, lag):
    """Two-sided test that mean(d)=0 with a Bartlett-kernel HAC variance."""
    n, m = len(d), d.mean(); u = d - m
    v = u @ u / n + 2 * sum((1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, lag + 1))
    t = m / np.sqrt(v / n)
    return m, t, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); out[i] = run
    return out


def boot_ci(hit, days, reps=2000, block=7, seed=0):
    """Moving-block bootstrap over days for mean coverage."""
    g = pd.DataFrame({"h": hit, "d": days}).groupby("d").h.agg(["sum", "count"]).to_numpy(float)
    n = len(g); rng = np.random.default_rng(seed); k = int(np.ceil(n / block))
    st = rng.integers(0, n - block + 1, (reps, k))
    idx = (st[..., None] + np.arange(block)).reshape(reps, -1)[:, :n]
    a = g[idx].sum(1)
    return np.percentile(a[:, 0] / a[:, 1], [2.5, 97.5])


def region_eval(region):
    p = read(region); sc = mase_scale(region); te = p[p.split == "test"]
    cols = [c for c in p.columns if "|" in c and not c.startswith("operator")]
    pt, iv, mo, hr, gm = [], [], [], [], []
    y = te.actual.to_numpy(); ok = te["operator|0"].notna().to_numpy()
    loc = (te.datetime_utc - pd.Timedelta(hours=1)).dt.tz_localize("UTC").dt.tz_convert(D.REGIONS[region])
    month, hod, day = loc.dt.strftime("%Y-%m").to_numpy(), loc.dt.hour.to_numpy(), loc.dt.strftime("%Y-%m-%d").to_numpy()
    for c in cols + ["operator|0"]:
        m, s = c.split("|"); f = te[c].to_numpy(); k = ok if m == "operator" else slice(None)
        e = y[k] - f[k]
        pt.append(dict(region=region, model=m, seed=int(s), mae=np.abs(e).mean(), rmse=np.sqrt((e**2).mean()),
                       mase=np.abs(e).mean() / sc, bias=e.mean(), n=len(e)))
    for c in cols:
        m, s = c.split("|")
        for a in ALPHAS:
            for meth in ("split", "aci"):
                yy, f, q, path, cap = intervals(p, c, a, meth)
                r = C.interval_metrics(yy, f, q, a); hit = np.abs(yy - f) <= q
                lo, hi = boot_ci(hit, day)
                mc = pd.Series(hit).groupby(month).mean(); mc = mc[pd.Series(month).value_counts() > 48]
                iv.append(dict(region=region, model=m, seed=int(s), level=round(1 - a, 2), method=meth, **r,
                               ci_lo=lo, ci_hi=hi, worst_month=mc.idxmin(), worst_month_cov=mc.min(), capped=cap))
                if m in MAIN:
                    g = pd.DataFrame(dict(hit=hit, w=2 * q, ae=np.abs(yy - f)))
                    for key, store, nm in ((month, mo, "month"), (hod, hr, "hour")):
                        t = g.groupby(key).mean().reset_index(names=nm)
                        store.append(t.assign(region=region, model=m, seed=int(s), level=round(1 - a, 2), method=meth))
            if m in ("hybrid", "gbm", "mlp"):
                for g_ in GAMMAS:
                    yy, f, q, path, cap = intervals(p, c, a, "aci", g_)
                    mc = pd.Series(np.abs(yy - f) <= q).groupby(month).mean()[pd.Series(month).value_counts() > 48]
                    gm.append(dict(region=region, model=m, seed=int(s), level=round(1 - a, 2), gamma=g_, capped=cap, worst_month_cov=mc.min(),
                                   **C.interval_metrics(yy, f, q, a)))
    # significance: loss averaged over seeds, then over local days; HAC lag 7 days
    sig = []
    def avg(m, kind):
        out = []
        for c in [x for x in cols if x.split("|")[0] == m]:
            f = te[c].to_numpy()
            if kind == "ae":
                out.append(np.abs(y - f))
            else:
                _, _, q, _, _ = intervals(p, c, 0.1, kind)
                out.append(2 * q + 20 * np.maximum(np.abs(y - f) - q, 0))
        return pd.Series(np.mean(out, 0)).groupby(day).mean().to_numpy()
    for kind in ("ae", "split", "aci"):
        h = avg("hybrid", kind)
        for m in ["snaive", "ridge", "gbm", "lstm", "mlp", "swap", "nocircuit"]:
            b = avg(m, kind); d, t, pv = nw_test(h - b, 7)
            sig.append(dict(region=region, loss={"ae": "absolute error"}.get(kind, f"winkler90 {kind}"), versus=m,
                            mean_diff=d, rel_diff_pct=100 * d / b.mean(), t=t, p=pv, n_days=len(b)))
    return pt, iv, mo, hr, gm, sig


def hourwise(region):
    """Exploratory check added after the main results: split conformal calibrated per local hour of day."""
    p = read(region); rows, by = [], []
    hod = (p.datetime_utc - pd.Timedelta(hours=1)).dt.tz_localize("UTC").dt.tz_convert(D.REGIONS[region]).dt.hour.to_numpy()
    ca, te = (p.split == "cal").to_numpy(), (p.split == "test").to_numpy(); y = p.actual.to_numpy()
    for c in [c for c in p.columns if "|" in c and c.split("|")[0] in MAIN]:
        m, s = c.split("|"); e = np.abs(y - p[c].to_numpy())
        for scheme in ("one width", "width per hour"):
            q = np.empty(len(p))
            for h in range(24):
                k = ca & (hod == h) if scheme != "one width" else ca
                q[hod == h] = C.quantile(np.sort(e[k]), 0.1)
            hit = pd.Series((e <= q)[te]).groupby(hod[te]).mean()
            rows.append(dict(region=region, model=m, seed=int(s), scheme=scheme, worst_hour_cov=hit.min(),
                             **C.interval_metrics(y[te], p[c].to_numpy()[te], q[te], 0.1)))
            by += [dict(region=region, model=m, seed=int(s), scheme=scheme, hour=h, coverage=v) for h, v in hit.items()]
    return rows, by


def noise_eval(region):
    p = read(region, "_noise"); rows = []
    te = (p.split == "test").to_numpy()
    for c in [c for c in p.columns if "|" in c]:
        lab, s = c.split("|"); clean = f"p0.0_sinf|{s}"
        pr, sh = lab[1:].split("_s")
        y, f = p.actual[te].to_numpy(), p[c][te].to_numpy(); e = np.abs(y - f)
        for a in ALPHAS:
            for name, meth, cc in (("split, clean calibration", "split", clean), ("split, noisy calibration", "split", c),
                                   ("aci, clean calibration", "aci", clean), ("aci, noisy calibration", "aci", c)):
                yy, ff, q, _, cap = intervals(p, c, a, meth, cal_col=cc)
                rows.append(dict(region=region, p=float(pr), shots=sh, seed=int(s), level=round(1 - a, 2), scheme=name,
                                 mae=e.mean(), rmse=np.sqrt((e**2).mean()), capped=cap, **C.interval_metrics(yy, ff, q, a)))
    return rows


def main():
    with ProcessPoolExecutor(2) as ex:
        ev = list(ex.map(region_eval, D.REGIONS)); nz = list(ex.map(noise_eval, D.REGIONS))
    hw = [hourwise(r) for r in D.REGIONS]
    pd.DataFrame([x for a, _ in hw for x in a]).to_csv(RES / "hourwise.csv", index=False)
    pd.DataFrame([x for _, b in hw for x in b]).to_csv(RES / "hourwise_by_hour.csv", index=False)
    names = ["point_metrics", "interval_metrics", "coverage_by_month", "coverage_by_hour", "aci_gamma"]
    for i, n in enumerate(names):
        rows = [r for e in ev for r in e[i]]
        (pd.concat(rows) if isinstance(rows[0], pd.DataFrame) else pd.DataFrame(rows)).to_csv(RES / f"{n}.csv", index=False)
    s = pd.DataFrame([r for e in ev for r in e[5]])
    s["p_holm"] = s.groupby(["region", "loss"]).p.transform(lambda x: holm(x.to_numpy()))
    s.to_csv(RES / "significance.csv", index=False)
    pd.DataFrame([r for z in nz for r in z]).to_csv(RES / "noise.csv", index=False)


if __name__ == "__main__":
    main()
