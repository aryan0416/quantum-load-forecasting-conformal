"""Checks added after review. Usage: python src/diagnostics.py [truncation|cost|tuning]
truncation: why ACI intervals hit the cap; cost: state-vector against density-matrix simulation;
tuning: final models retrained with the configuration that is best on average over three tuning seeds."""
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
import conformal as C
import data as D
import evaluate as E
import models as M
import train as T


def truncation():
    rows, eps = [], []
    for r in D.REGIONS:
        p = E.read(r); te, ca = p[p.split == "test"], p[p.split == "cal"]
        y, hours = te.actual.to_numpy(), te.hour.to_numpy()
        for g in (0.005, 0.001):
            for delay in (24, 1):
                for s in T.SEEDS:
                    f = te[f"hybrid|{s}"].to_numpy(); sc = np.abs(ca.actual - ca[f"hybrid|{s}"]).to_numpy()
                    q, path, cap = C.aci(sc, hours, y, f, 0.1, g, delay)
                    m = C.interval_metrics(y, f, q, 0.1)
                    rows.append(dict(region=r, gamma=g, delay_h=delay, seed=s, capped=cap, min_level=path.min(),
                                     **{k: m[k] for k in ("coverage", "width", "winkler")}))
                    if g == 0.005 and delay == 24:
                        c = path < 1 / (len(sc) + 1); miss = np.abs(y - f) > q
                        st = np.where(c & ~np.r_[False, c[:-1]])[0]
                        last = -10**6
                        for i in st:
                            if i - last > 48:  # capped stretches less than two days apart count as one episode
                                e = dict(region=r, seed=s, start_utc=te.datetime_utc.iloc[i], misses_prev_72h=int(miss[max(0, i - 72):i].sum()), capped_hours=0)
                                eps.append(e)
                            j = i
                            while j < len(c) and c[j]:
                                j += 1
                            e["capped_hours"] += j - i; last = j
    pd.DataFrame(rows).to_csv(T.RES / "aci_delay.csv", index=False)
    pd.DataFrame(eps).to_csv(T.RES / "aci_episodes.csv", index=False)


def cost():
    """Median forward time of one batch on one thread, and memory of the state."""
    import pennylane as qml
    torch.set_num_threads(1); rows = []
    for n, bs, reps in ((4, 2048, 9), (6, 256, 5)):
        M.NQ = n
        a, w = torch.rand(bs, n), torch.rand(2, n, 3)
        pure = qml.QNode(lambda a, w: (M.circuit_ops(a, w), qml.probs(wires=range(n)))[1], qml.device("default.qubit", wires=n), interface="torch")
        mixed = qml.QNode(lambda a, w, p: (M.circuit_ops(a, w, p), qml.probs(wires=range(n)))[1], qml.device("default.mixed", wires=n), interface="torch")
        for name, f, k in (("state vector", lambda: pure(a, w), 1), ("density matrix, p=0", lambda: mixed(a, w, 0.0), 2),
                           ("density matrix, p=0.01", lambda: mixed(a, w, 0.01), 2)):
            with torch.no_grad():
                f(); ts = []
                for _ in range(reps):
                    t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
            rows.append(dict(qubits=n, simulator=name, batch=bs, ms_per_1000=1e6 * np.median(ts) / bs, state_entries=2**(k * n)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(T.RES / "sim_cost.csv", index=False)


def tuning():
    t = pd.read_csv(T.RES / "tuning_seeds.csv")
    mean = t.groupby(["region", "model", "cfg"]).val_mse.mean()
    jobs, info = [], []
    for (r, m), g in t.groupby(["region", "model"]):
        picks = g.loc[g.groupby("seed").val_mse.idxmin()].set_index("seed").cfg
        avg = mean[r, m]
        info.append(dict(region=r, model=m, used=picks[100], best_on_average=avg.idxmin(), picks_agree=picks.nunique() == 1,
                         loss_of_used_vs_best_pct=100 * (avg[picks[100]] / avg.min() - 1),
                         spread_seeds_pct=100 * (g.groupby("cfg").val_mse.std() / avg).mean(),
                         spread_cfg_pct=100 * avg.std() / avg.mean()))
        # the "alt_" tag keeps the saved weights of the main models untouched
        jobs += [(r, m, json.loads(avg.idxmin()), s, "alt_" + m, {}) for s in T.SEEDS]
    pd.DataFrame(info).to_csv(T.RES / "tuning_sensitivity.csv", index=False)
    rows = []
    for r in T.pool_run(jobs):
        d = T.load(r["region"])[0]; te = d["masks"]["test"][r["out"]]
        rows.append(dict(region=r["region"], model=r["model"].removeprefix("alt_"), seed=r["seed"], cfg=r["cfg"],
                         test_mae=np.abs(r["pred"] - d["y"][r["out"]])[te].mean()))
    pd.DataFrame(rows).sort_values(["region", "model", "seed"]).to_csv(T.RES / "tuning_retrained.csv", index=False)


if __name__ == "__main__":
    {"truncation": truncation, "cost": cost, "tuning": tuning}[sys.argv[1]]()
