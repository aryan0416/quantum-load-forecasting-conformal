"""Leakage, simulator and conformal sanity checks. Usage: python src/checks.py"""
import numpy as np
import torch
import conformal as C
import data as D
import models as M


def main():
    d = D.make("ISNE"); sc = D.fit_scale(d); i = 30000
    y = d["y"].copy(); y[i - 23:] += 9999                      # everything after the origin t-24
    e = D.make("ISNE", y=y)
    assert np.array_equal(d["X"][i], e["X"][i]) and d["base"][i] == e["base"][i]
    assert np.array_equal(D.sequences(d, np.array([i]), sc), D.sequences(e, np.array([i]), sc))
    y = d["y"].copy(); y[i - 24] += 9999
    assert not np.array_equal(d["X"][i], D.make("ISNE", y=y)["X"][i])
    assert (sum(v.astype(int) for v in d["masks"].values()) <= 1).all()
    n = d["X"].shape[1]; h, x = M.Hybrid(n, 2), torch.randn(50, n)
    assert (h(x) - h.forward_noisy(x)).abs().max() < 1e-5      # density matrix = state vector at p=0
    assert [M.n_params(m) for m in (h, M.MLP(n), M.ClassicalSwap(n))] == [125, 126, 125]
    r = np.random.default_rng(0); s, z = np.abs(r.normal(size=8000)), r.normal(size=8000)
    assert abs(C.interval_metrics(z, 0, C.split(s, .1, 8000), .1)["coverage"] - .9) < .01
    z = z * np.linspace(1, 2, 8000); q = C.aci(s, np.arange(8000), z, 0 * z, .1, .005)[0]
    assert np.mean(np.abs(z) <= C.split(s, .1, 8000)) < .8 and abs(np.mean(np.abs(z) <= q) - .9) < .01
    print("all checks passed")


if __name__ == "__main__":
    main()
