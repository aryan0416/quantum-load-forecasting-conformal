"""Added after review: repeat the 12-point grid of the hybrid and matched MLP with two more tuning seeds."""
import pandas as pd
import data as D
import train as T

if __name__ == "__main__":
    jobs = [(r, n, c, s, n, dict(want_pred=False)) for n in ("hybrid", "mlp") for r in D.REGIONS for s in (101, 102) for c in T.GRIDS[n]]
    new = pd.DataFrame(list(T.pool_run(jobs)))
    old = pd.read_csv(T.RES / "tuning.csv").query("model in ['hybrid', 'mlp']")
    pd.concat([old, new]).sort_values(["region", "model", "cfg", "seed"]).to_csv(T.RES / "tuning_seeds.csv", index=False)
