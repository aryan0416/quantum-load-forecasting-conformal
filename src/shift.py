"""Controlled demand-shift stress test. Real test-year demand is altered from 1 June 2026 on;
features are rebuilt from the altered series and the already-trained models are re-run without
refitting. These runs use modified data by design and are labelled as such everywhere."""
import json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch
import conformal as C
import data as D
import train as T

START = pd.Timestamp("2026-06-01")


def altered(d, kind):
    y = d["y"].copy(); on = np.asarray(d["index"] >= START)
    if kind == "level +10%":
        y[on] *= 1.10
    if kind == "evening +10%":
        y[on & np.isin(d["loc"].hour, range(17, 22))] *= 1.10
    if kind == "volatility x1.5":                     # stretch deviations from the prior-week mean
        m = pd.Series(d["y"]).rolling(168).mean().to_numpy()
        y[on] = (m + 1.5 * (d["y"] - m))[on]
    return y


def job(a):
    region, seed = a; torch.set_num_threads(1)
    d, sc, Z, t = T.load(region); tr = d["masks"]["train"]; va = d["masks"]["val"]
    runs = pd.read_csv(D.ROOT / "results" / "runs.csv")
    cfg = lambda m: json.loads(runs[(runs.region == region) & (runs.model == m) & (runs.seed == seed)].cfg.iloc[0])
    models = {}
    for tag in ("hybrid", "mlp", "swap"):
        m = T.build(tag, Z.shape[1], cfg(tag))
        m.load_state_dict(torch.load(D.ROOT / "results" / "weights" / f"{region}_{tag}_{seed}.pt"))
        models[tag] = lambda X, m=m: m(torch.tensor(X, dtype=torch.float32)).detach().numpy()
    import lightgbm as lgb
    g = lgb.LGBMRegressor(n_estimators=2000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                          n_jobs=1, verbose=-1, deterministic=True, **cfg("gbm"))
    g.fit(Z[tr], t[tr], eval_X=(Z[va],), eval_y=(t[va],), callbacks=[lgb.early_stopping(50, verbose=False)])
    models["gbm"] = g.predict
    rows = []; cal, te = d["masks"]["cal"], d["masks"]["test"]
    for kind in ("none", "level +10%", "evening +10%", "volatility x1.5"):
        e = D.make(region, y=altered(d, kind)); X = (e["X"] - sc["mu"]) / sc["sd"]
        idx = np.asarray(d["index"])[te]; after = idx >= np.datetime64(START)
        early = after & (idx < np.datetime64(START + pd.Timedelta(days=28)))
        fs = {k: (f(X[cal]) * sc["s"] + e["base"][cal], f(X[te]) * sc["s"] + e["base"][te]) for k, f in models.items()}
        if seed == 0:
            fs["snaive"] = (e["base"][cal], e["base"][te])
        for tag, (fc, ft) in fs.items():
            s = np.abs(e["y"][cal] - fc); y = e["y"][te]
            for al in (0.1, 0.05):
                for meth in ("split", "aci"):
                    q = C.split(s, al, len(y)) if meth == "split" else C.aci(s, np.where(te)[0], y, ft, al, 0.005)[0]
                    for per, w in (("first 28 days", early), ("all after shift", after)):
                        rows.append(dict(region=region, model=tag, seed=seed, shift=kind, level=round(1 - al, 2), method=meth,
                                         period=per, mae=np.abs(y - ft)[w].mean(), **C.interval_metrics(y[w], ft[w], q[w], al)))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as ex:
        r = [x for z in ex.map(job, [(r, s) for r in D.REGIONS for s in T.SEEDS]) for x in z]
    pd.DataFrame(r).to_csv(D.ROOT / "results" / "shift.csv", index=False)
