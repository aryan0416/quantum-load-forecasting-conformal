"""Tune and train all forecasters. Usage: python src/train.py [pilot|tune|final|noise]"""
import itertools, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from sklearn.linear_model import Ridge
import data as D
import models as M

RES = D.ROOT / "results"
PRED = RES / "predictions"
SEEDS = [0, 1, 2, 3, 4]
MAX_EPOCHS, PATIENCE = 30, 5
# 12 configurations for every tuned model
GRIDS = {
    "ridge": [dict(alpha=a) for a in np.logspace(-2, 5, 12).round(6).tolist()],
    "gbm": [dict(num_leaves=n, learning_rate=l, min_child_samples=m)
            for n, l, m in itertools.product([15, 31, 63], [0.03, 0.1], [20, 100])],
    "lstm": [dict(hidden=h, lr=l, batch=b) for h, l, b in itertools.product([8, 16], [1e-3, 3e-3, 1e-2], [128, 512])],
}
_nn = [dict(lr=l, batch=b, wd=w) for l, b, w in itertools.product([3e-3, 1e-2, 3e-2], [128, 512], [0.0, 1e-4])]
for _m in ["hybrid", "mlp", "swap"]:
    GRIDS[_m] = _nn
_cache = {}


def load(region):
    if region not in _cache:
        d = D.make(region); sc = D.fit_scale(d)
        Z = (d["X"] - sc["mu"]) / sc["sd"]
        t = (d["y"] - d["base"]) / sc["s"]
        _cache[region] = (d, sc, Z, t)
    return _cache[region]


def build(name, nf, cfg):
    if name.startswith("hybrid"):
        return M.Hybrid(nf, cfg.get("depth", 2))
    return {"mlp": lambda: M.MLP(nf), "swap": lambda: M.ClassicalSwap(nf),
            "nocircuit": lambda: M.NoCircuit(nf), "lstm": lambda: M.LSTM(nf, cfg.get("hidden", 16))}[name]()


def fit(region, name, cfg, seed, epochs=MAX_EPOCHS, want_pred=True, save=None):
    torch.set_num_threads(1)
    d, sc, Z, t = load(region)
    tr, va = (np.where(d["masks"][k])[0] for k in ("train", "val"))
    out = np.where(d["masks"]["val"] | d["masks"]["cal"] | d["masks"]["test"])[0]
    t0 = time.perf_counter()
    if name in ("ridge", "gbm"):
        if name == "ridge":
            m = Ridge(alpha=cfg["alpha"]).fit(Z[tr], t[tr]); npar = Z.shape[1] + 1; ep = 0
        else:
            m = lgb.LGBMRegressor(n_estimators=2000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=seed, n_jobs=1, verbose=-1, deterministic=True, **cfg)
            m.fit(Z[tr], t[tr], eval_X=(Z[va],), eval_y=(t[va],), callbacks=[lgb.early_stopping(50, verbose=False)])
            ep = m.best_iteration_; npar = int(ep * cfg["num_leaves"])
        secs = time.perf_counter() - t0
        f = m.predict
        vl = float(np.mean((f(Z[va]) - t[va])**2))
        pred = f(Z[out]) if want_pred else None
    else:
        torch.manual_seed(seed)
        model = build(name, Z.shape[1], cfg); npar = M.n_params(model)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
        Zt, tt = torch.tensor(Z, dtype=torch.float32), torch.tensor(t, dtype=torch.float32)
        is_seq = name == "lstm"

        def run(i):
            x = Zt[i]
            return model(torch.tensor(D.sequences(d, i, sc), dtype=torch.float32), x) if is_seq else model(x)

        def predict(idx):
            with torch.no_grad():
                return torch.cat([run(idx[j:j + 2048]) for j in range(0, len(idx), 2048)]).numpy()

        rng = np.random.default_rng(seed); best, state, bad = np.inf, None, 0
        for ep in range(1, epochs + 1):
            perm = rng.permutation(tr)
            for j in range(0, len(perm), cfg["batch"]):
                b = perm[j:j + cfg["batch"]]
                loss = ((run(b) - tt[b])**2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            vl = float(np.mean((predict(va) - t[va])**2))
            if vl < best - 1e-5:
                best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        model.load_state_dict(state); vl = best
        secs = time.perf_counter() - t0
        pred = predict(out) if want_pred else None
        if save:
            torch.save(model.state_dict(), save)
    r = dict(region=region, model=name, seed=seed, cfg=json.dumps(cfg), val_mse=vl,
             train_seconds=secs, epochs=ep, n_params=npar)
    if want_pred:
        r["pred"] = pred * sc["s"] + d["base"][out]; r["out"] = out
    return r


def job(a):
    region, name, cfg, seed, tag, kw = a
    save = str(RES / "weights" / f"{region}_{tag}_{seed}.pt") if (tag.startswith("hybrid") or tag in ("mlp", "swap")) and kw.get("want_pred", True) else None
    r = fit(region, name, cfg, seed, save=save, **kw); r["model"] = tag
    return r


def pool_run(jobs, workers=4):
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        fs = [ex.submit(job, j) for j in jobs]
        for i, f in enumerate(as_completed(fs), 1):
            r = f.result()
            print(f"[{i}/{len(jobs)}] {r['region']} {r['model']} s{r['seed']} val={r['val_mse']:.4f} "
                  f"{r['train_seconds']:.0f}s ep={r['epochs']} {r['cfg']}", flush=True)
            yield r


def pilot():
    kw = dict(epochs=2, want_pred=False)
    jobs = [("ISNE", n, GRIDS[n][0] if n != "hybrid" else c, 0, n, kw)
            for n in ["ridge", "gbm", "lstm", "mlp", "swap"] for c in [0]]
    jobs += [("ISNE", "hybrid", dict(lr=1e-2, batch=b, wd=0.0, depth=L), 0, f"hybrid_L{L}_b{b}", kw)
             for L, b in [(2, 128), (2, 512), (4, 128)]]
    pd.DataFrame(list(pool_run(jobs))).to_csv(RES / "pilot.csv", index=False)


def tune():
    jobs = [(r, n, c, 100, n, dict(want_pred=False)) for n in ["hybrid", "lstm", "gbm", "mlp", "swap", "ridge"]
            for r in D.REGIONS for c in GRIDS[n]]
    df = pd.DataFrame(list(pool_run(jobs))).sort_values(["region", "model", "val_mse"])
    df.to_csv(RES / "tuning.csv", index=False)


def final():
    t = pd.read_csv(RES / "tuning.csv")
    best = {(r, m): json.loads(g.loc[g.val_mse.idxmin(), "cfg"]) for (r, m), g in t.groupby(["region", "model"])}
    jobs = []
    for r in D.REGIONS:
        for s in SEEDS:
            h = best[r, "hybrid"]
            jobs += [(r, "hybrid", dict(h, depth=L), s, "hybrid" if L == 2 else f"hybrid_L{L}", {}) for L in (4, 3, 2, 1)]
            jobs += [(r, "lstm", best[r, "lstm"], s, "lstm", {}), (r, "gbm", best[r, "gbm"], s, "gbm", {}),
                     (r, "mlp", best[r, "mlp"], s, "mlp", {}), (r, "swap", best[r, "swap"], s, "swap", {}),
                     (r, "nocircuit", h, s, "nocircuit", {})]
        jobs.append((r, "ridge", best[r, "ridge"], 0, "ridge", {}))
    jobs.sort(key=lambda j: -j[2].get("depth", 0))
    PRED.mkdir(exist_ok=True); (RES / "weights").mkdir(exist_ok=True)
    runs, preds = [], {r: {} for r in D.REGIONS}
    for r in pool_run(jobs):
        preds[r["region"]][f"{r['model']}|{r['seed']}"] = pd.Series(r.pop("pred"), index=r.pop("out")); runs.append(r)
    pd.DataFrame(runs).sort_values(["region", "model", "seed"]).to_csv(RES / "runs.csv", index=False)
    for r in D.REGIONS:
        d = load(r)[0]
        p = pd.DataFrame(preds[r]).sort_index(axis=1)
        i = p.index.to_numpy()
        split = np.select([d["masks"]["val"][i], d["masks"]["cal"][i]], ["val", "cal"], "test")
        p.insert(0, "datetime_utc", d["index"][i]); p.insert(1, "split", split); p.insert(2, "actual", d["y"][i])
        p.insert(3, "snaive|0", d["base"][i]); p.insert(4, "operator|0", d["operator"][i])
        p.round(2).to_csv(PRED / f"{r}.csv.gz", index=False)


NOISE = [(0.0, None), (0.0, 1024), (0.001, None), (0.005, None), (0.01, None), (0.01, 1024), (0.05, None)]


def noise_job(a):
    region, seed = a
    torch.set_num_threads(1)
    d, sc, Z, t = load(region)
    out = np.where(d["masks"]["cal"] | d["masks"]["test"])[0]
    cfg = pd.read_csv(RES / "runs.csv").query("region==@region and model=='hybrid' and seed==@seed").cfg.iloc[0]
    m = M.Hybrid(Z.shape[1], json.loads(cfg)["depth"])
    m.load_state_dict(torch.load(RES / "weights" / f"{region}_hybrid_{seed}.pt"))
    x = torch.tensor(Z[out], dtype=torch.float32); rng = np.random.default_rng(1000 + seed); res = {}
    for p, shots in NOISE:
        f = m.forward_noisy(x, p, shots, rng).numpy()
        res[f"p{p}_s{shots or 'inf'}|{seed}"] = f * sc["s"] + d["base"][out]
    return region, pd.DataFrame(res, index=out)


def noise():
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as ex:
        got = list(ex.map(noise_job, [(r, s) for r in D.REGIONS for s in SEEDS]))
    for r in D.REGIONS:
        d = load(r)[0]; p = pd.concat([g for q, g in got if q == r], axis=1); i = p.index.to_numpy()
        p.insert(0, "datetime_utc", d["index"][i]); p.insert(1, "split", np.where(d["masks"]["cal"][i], "cal", "test"))
        p.insert(2, "actual", d["y"][i]); p.round(2).to_csv(PRED / f"{r}_noise.csv.gz", index=False)


if __name__ == "__main__":
    {"pilot": pilot, "tune": tune, "final": final, "noise": noise}[sys.argv[1]]()
