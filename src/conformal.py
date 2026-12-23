"""Split conformal and Adaptive Conformal Inference (ACI) for direct 24 h-ahead forecasts."""
import numpy as np


def quantile(sorted_scores, alpha):
    """ceil((n+1)(1-alpha))-th smallest score. Returns inf when that rank exceeds n."""
    n = len(sorted_scores)
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))
    return np.inf if k > n else sorted_scores[max(k, 1) - 1]


def split(cal_scores, alpha, n):
    return np.full(n, quantile(np.sort(cal_scores), alpha))


def aci(cal_scores, hours, y, f, alpha, gamma, delay=24):
    """ACI with a fixed calibration set.

    The interval for target hour t is issued at t-24, so only errors for targets up to t-24 may
    update alpha. An unbounded interval is truncated at the largest calibration score, and those
    hours are counted. `err` records misses of the truncated interval, which is what is issued;
    the update uses the same record. Returns half-widths, the alpha path and the truncated share.
    `hours` are integer hour indices; missing hours carry no update.
    """
    s = np.sort(cal_scores); at = alpha; q = np.empty(len(y)); path = np.empty(len(y))
    err = {}; pending = 0; capped = 0
    for i, h in enumerate(hours):
        while pending < i and hours[pending] <= h - delay:
            at += gamma * (alpha - err[pending]); pending += 1
        path[i] = at
        w = 0.0 if at >= 1 else quantile(s, max(at, 0.0))
        if np.isinf(w):
            w = s[-1]; capped += 1
        q[i] = w; err[i] = float(abs(y[i] - f[i]) > w)
    return q, path, capped / len(y)


def interval_metrics(y, f, q, alpha):
    e = np.abs(y - f); miss = np.maximum(e - q, 0)
    return dict(coverage=float(np.mean(e <= q)), width=float(np.mean(2 * q)),
                winkler=float(np.mean(2 * q + 2 / alpha * miss)))
