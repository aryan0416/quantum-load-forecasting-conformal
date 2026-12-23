"""Build chapter/chapter.docx, table CSVs and chart source data from results/. Needs pandoc for equations."""
import json
import numpy as np
import pandas as pd
import data as D
import diagrams as G
import docxlib as L
import refs
import text_front as F
import text_results as T

RES, FIG, OUT = D.ROOT / "results", D.ROOT / "figures", D.ROOT / "chapter"
NAMES = {"snaive": "Seasonal naive", "ridge": "Ridge", "gbm": "Gradient boosting", "lstm": "LSTM", "mlp": "Matched MLP",
         "hybrid": "Hybrid (L = 2)", "operator": "Operator forecast†", "swap": "Classical swap", "nocircuit": "No circuit",
         "hybrid_L1": "Hybrid (L = 1)", "hybrid_L3": "Hybrid (L = 3)", "hybrid_L4": "Hybrid (L = 4)"}
SHORT = {"snaive": "Naive", "ridge": "Ridge", "gbm": "Boosting", "lstm": "LSTM", "mlp": "MLP", "hybrid": "Hybrid"}
MAIN = ["snaive", "ridge", "gbm", "lstm", "mlp", "hybrid"]
REG = {"ISNE": "ISNE", "ERCO": "ERCOT"}


def ms(x, f="{:,.0f}"):
    """mean ± SD over seeds; mean only for deterministic models."""
    return f.format(x.mean()) if len(x) < 2 else f"{f.format(x.mean())} ± {f.format(x.std(ddof=1))}"


def pv(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
def pct(x, n=1): return f"{100 * x:.{n}f}"


def load():
    R = {n: pd.read_csv(RES / f"{n}.csv") for n in ("data_summary", "tuning", "runs", "point_metrics", "interval_metrics", "coverage_by_month",
                                                     "coverage_by_hour", "hourwise", "hourwise_by_hour", "aci_gamma", "significance", "noise", "shift",
                                                     "aci_delay", "sim_cost", "tuning_sensitivity", "tuning_retrained")}
    R["aci_episodes"] = pd.read_csv(RES / "aci_episodes.csv", parse_dates=["start_utc"])
    R["noise"]["shots"] = ["inf" if x == np.inf else str(int(x)) for x in R["noise"].shots]
    return R


def tables(R):
    t = {}
    pm, im, sg, rn = R["point_metrics"], R["interval_metrics"], R["significance"], R["runs"]
    t["data"] = (["Block", "Period", "ISNE hours", "ISNE mean / max (MW)", "ERCOT hours", "ERCOT mean / max (MW)"],
                 [[n, per] + sum(([f"{int(r.used):,}", f"{r.mean_mw:,.0f} / {r.max_mw:,.0f}"] for r in
                   [R["data_summary"].query("split==@k and region==@g").iloc[0] for g in REG]), [])
                  for k, n, per in (("train", "Training", "Dec 2021–Nov 2023"), ("val", "Validation", "Dec 2023–Nov 2024"),
                                    ("cal", "Calibration", "Dec 2024–Nov 2025"), ("test", "Test", "Dec 2025–Nov 2026"))])
    def cfg(m, g):
        if m == "snaive": return "none"
        c = json.loads(rn.query("model==@m and region==@g").cfg.iloc[0])
        if m == "ridge": return f"penalty {c['alpha']:.3g}"
        if m == "gbm": return f"{c['num_leaves']} leaves, rate {c['learning_rate']}"
        h = f"{c['hidden']} units, " if m == "lstm" else ""
        return f"{h}rate {c['lr']}, batch {c['batch']}"
    rows = []
    for m in MAIN + ["swap", "nocircuit"]:
        x = rn[rn.model == m]
        npar = "0" if m == "snaive" else ("trees" if m == "gbm" else f"{int(x.n_params.iloc[0]):,}")
        tm = ["–"] * 2 if m == "snaive" else [(lambda s: "<0.1" if s.mean() < .1 else ms(s, "{:.1f}"))(x[x.region == g].train_seconds) for g in REG]
        rows.append([NAMES[m], npar, cfg(m, "ISNE"), cfg(m, "ERCO")] + tm)
    t["models"] = (["Model", "Weights", "Setting, ISNE", "Setting, ERCOT", "Time ISNE (s)", "Time ERCOT (s)"], rows)
    rows = []
    for g in REG:
        for m in MAIN + ["operator"]:
            x = pm.query("region==@g and model==@m")
            s = sg.query("region==@g and versus==@m and loss=='absolute error'")
            rows.append([REG[g] if m == "snaive" else "", NAMES[m], ms(x.mae), ms(x.rmse), ms(x.mase, "{:.3f}"),
                         f"{s.rel_diff_pct.iloc[0]:+.1f}".replace("-", "−") if len(s) else "–", pv(s.p_holm.iloc[0]) if len(s) else "–"])
    t["point"] = (["Region", "Model", "MAE (MW)", "RMSE (MW)", "MASE", "Hybrid vs. model (%)", "Adjusted p"], rows)
    for lv in (0.9, 0.95):
        rows = []
        for g in REG:
            for m in MAIN:
                r = [REG[g] if m == "snaive" else "", NAMES[m]]
                for meth in ("split", "aci"):
                    x = im.query("region==@g and model==@m and method==@meth and level==@lv")
                    r += [pct(x.coverage.mean()), f"{x.width.mean():,.0f}", f"{x.winkler.mean():,.0f}"]
                rows.append(r)
        t[f"int{int(lv*100)}"] = (["Region", "Model", "Split: coverage (%)", "Width (MW)", "Winkler", "ACI: coverage (%)", "Width (MW)", "Winkler"], rows)
    rows = []
    for m in ["hybrid_L1", "hybrid", "hybrid_L3", "hybrid_L4", "swap", "nocircuit", "mlp"]:
        r = [NAMES[m], f"{int(rn[rn.model==m].n_params.iloc[0])}"]
        for g in REG:
            x = im.query("region==@g and model==@m and method=='aci' and level==0.9")
            r += [ms(pm.query("region==@g and model==@m").mase, "{:.3f}"), pct(x.coverage.mean()), f"{x.width.mean():,.0f}"]
        rows.append(r)
    t["ablation"] = (["Variant", "Weights", "ISNE MASE", "Coverage (%)", "Width (MW)", "ERCOT MASE", "Coverage (%)", "Width (MW)"], rows)
    rows = []; nz = R["noise"].query("level==0.9")
    for g in REG:
        for p, sh in ((0, "inf"), (0, "1024"), (.001, "inf"), (.005, "inf"), (.01, "inf"), (.01, "1024"), (.05, "inf")):
            x = nz[(nz.region == g) & (nz.p == p) & (nz.shots == sh)]
            r = [REG[g] if (p, sh) == (0, "inf") else "", f"{p:g}", "exact" if sh == "inf" else "1,024", f"{x.mae.mean():,.0f}"]
            for sc in ("split, clean calibration", "split, noisy calibration", "aci, clean calibration"):
                y = x[x.scheme == sc]; r += [pct(y.coverage.mean()), f"{y.width.mean():,.0f}"]
            rows.append(r)
    t["noise"] = (["Region", "p", "Shots", "MAE (MW)", "Split, noise-free calibration: coverage (%)", "Width (MW)",
                   "Split, noisy calibration: coverage (%)", "Width (MW)", "ACI, noise-free calibration: coverage (%)", "Width (MW)"], rows)
    rows = []; sh = R["shift"].query("level==0.9")
    lab = {"none": "None", "level +10%": "Level", "evening +10%": "Evening", "volatility x1.5": "Volatility"}
    for g in REG:
        for k in lab:
            r = [REG[g] if k == "none" else "", lab[k]]
            for m in ("hybrid", "mlp", "gbm"):
                x = sh[(sh.region == g) & (sh["shift"] == k) & (sh.model == m)]
                a = lambda meth, per, c="coverage": x[(x.method == meth) & (x.period == per)][c].mean()
                if m == "hybrid":
                    r += [f"{a('split','all after shift','mae'):,.0f}", pct(a("split", "first 28 days")), pct(a("aci", "first 28 days"))]
                r += [pct(a("split", "all after shift")), pct(a("aci", "all after shift"))]
                if m == "hybrid": r.append(f"{a('split','all after shift','width'):,.0f} / {a('aci','all after shift','width'):,.0f}")
            rows.append(r)
    t["shift"] = (["Region", "Shift", "MAE", "28 d, split", "28 d, ACI", "All, split", "All, ACI", "Width split / ACI (MW)",
                   "MLP split", "MLP ACI", "GBM split", "GBM ACI"], rows)
    for k, (h, r) in t.items():
        pd.DataFrame(r, columns=h).to_csv(RES / "tables" / f"{k}.csv", index=False)
    return t


def charts(R):
    c = {}
    pm = R["point_metrics"]; ag = lambda m, g: pm.query("model==@m and region==@g").mase
    ms_ = MAIN[1:]
    c["mase"] = [dict(kind="bar", cats=[SHORT[m] for m in ms_], ytitle="MASE (lower is better)", ymin=0, ymax=.8, step=.2, labels=True,
                      series=[(REG[g], [ag(m, g).mean() for m in ms_], col) for g, col in (("ISNE", L.BLUE), ("ERCO", L.ORANGE))],
                      fmt="0.00",
                      alt="Bar chart of mean absolute scaled error by model and region")]
    mo = R["coverage_by_month"].query("model=='hybrid' and level==0.9")
    c["month"] = []
    for i, g in enumerate(REG):
        q = mo[mo.region == g].groupby(["method", "month"]).hit.mean().unstack(0) * 100
        q = q[q.index >= "2025-12"]
        c["month"].append(dict(kind="line", cats=[pd.Timestamp(m + "-01").strftime("%b") for m in q.index], ytitle="Coverage (%)", xtitle="Month, Dec 2025–Nov 2026",
                               title=f"({'ab'[i]}) {REG[g]}", ymin=60, ymax=100, step=10, fmt="0", target=("Target 90%", 90),
                               series=[("Split", q["split"].tolist(), L.BLUE), ("ACI", q["aci"].tolist(), L.ORANGE)],
                               alt=f"Monthly coverage of 90% intervals for the hybrid model in {REG[g]}"))
    hb = R["hourwise_by_hour"].query("model=='hybrid'"); c["hour"] = []
    for i, g in enumerate(REG):
        q = hb[hb.region == g].groupby(["scheme", "hour"]).coverage.mean().unstack(0) * 100
        c["hour"].append(dict(kind="line", cats=[str(h) for h in q.index], ytitle="Coverage (%)", xtitle="Local hour of day (start)", title=f"({'ab'[i]}) {REG[g]}",
                              ymin=60, ymax=100, step=10, fmt="0", target=("Target 90%", 90), label_every=3,
                              series=[("One width", q["one width"].tolist(), L.BLUE), ("Width per hour", q["width per hour"].tolist(), L.AQUA)],
                              alt=f"Coverage of 90% split intervals by hour of day for the hybrid model in {REG[g]}"))
    nz = R["noise"].query("level==0.9 and shots=='inf'"); c["noise"] = []
    for i, (v, yt, k, lo, hi, st) in enumerate((("coverage", "Coverage (%)", 100, 60, 100, 10), ("width", "Mean width relative to p = 0", 1, 0.8, 2, 0.2))):
        q = nz[nz.region == "ERCO"].groupby(["scheme", "p"])[v].mean().unstack(0) * k
        if v == "width": q = q / q.iloc[0]
        c["noise"].append(dict(kind="line", cats=[f"{p:g}" for p in q.index], ytitle=yt, xtitle="Depolarising probability p per gate", title=f"({'ab'[i]}) " + ("Coverage" if i == 0 else "Width"),
                               ymin=lo, ymax=hi, step=st, fmt="0" if i == 0 else "0.0", target=("Target 90%", 90) if i == 0 else None,
                               series=[("Split, clean", q["split, clean calibration"].tolist(), L.BLUE), ("Split, noisy", q["split, noisy calibration"].tolist(), L.ORANGE),
                                       ("ACI, clean", q["aci, clean calibration"].tolist(), L.AQUA)], alt=f"{yt} against depolarising probability, ERCOT"))
    for k, specs in c.items():
        for i, s in enumerate(specs):
            pd.DataFrame({"category": s["cats"], **{n: v for n, v, _ in s["series"]}}
                         ).to_csv(FIG / f"{k}_{i + 1}.csv", index=False)
    return c


AUTHORS = json.loads((OUT / "authors.json").read_text())
# Contact addresses are kept out of version control; the build works without them.
EMAILS = json.loads((OUT / "emails.json").read_text()) if (OUT / "emails.json").exists() else {}


def main():
    for p in (FIG, OUT, RES / "tables"): p.mkdir(exist_ok=True)
    R = load(); tb = tables(R); ch = charts(R); X = T.build(R)
    C = refs.Cites(); d = L.Doc(F.TITLE, "; ".join(a["name"] for a in AUTHORS)); d.d.core_properties.keywords = "; ".join(X["keywords"])
    d.load_math([f"${v}$" for k, v in vars(F).items() if k.startswith("EQ_")])
    base = d.math
    def allstr(o):
        if isinstance(o, str): yield o
        elif isinstance(o, dict):
            for v in o.values(): yield from allstr(v)
        elif isinstance(o, (list, tuple)):
            for v in o: yield from allstr(v)
    d.load_math(list(allstr([v for k, v in vars(F).items() if k.isupper() and not k.startswith("EQ_")])) + list(allstr(X)))
    d.math.update(base)
    P = lambda t, **k: d.p(C.sub(t), **k)
    cap = lambda t, table=False: d.caption(C.sub(t), table)
    d.d.add_paragraph(F.TITLE, style="Title")
    for i, a in enumerate(AUTHORS):
        d.p(a["name"], align=L.AL.CENTER, after=0); d.p(a["affiliation"], align=L.AL.CENTER, after=0)
        d.p(EMAILS.get(a["name"], ""), align=L.AL.CENTER, after=10 if i == len(AUTHORS) - 1 else 4)
    d.h("Abstract"); P(X["abstract"])
    d.h("Keywords"); P("; ".join(X["keywords"]))
    d.h("1. Introduction")
    for t in F.INTRO: P(t)
    for t in F.RQS: P(t, indent=0.0, after=3)
    P(F.INTRO2)
    d.h("2. Background"); d.h("2.1 Variational circuits as trainable layers", 2)
    for t in F.BG1: P(t)
    d.h("2.2 Conformal prediction and time series", 2)
    for t in F.BG2: P(t)
    d.h("3. Related Work and Gap")
    for t in F.RELATED: P(t)
    cap("Table 1. Closest prior studies and the position of this chapter", True)
    d.table(F.GAP_HEAD, [[C.sub(x) for x in r] for r in F.GAP_ROWS], [3.5, 3.6, 2.8, 2.5, 2.2, 2.2], note=C.sub(F.GAP_NOTE), left=1, size=9)
    d.h("4. Methodology"); d.h("4.1 Forecasting task", 2)
    P(F.METHOD_TASK[0], after=2); d.eq(F.EQ_TARGET, 1); P(F.METHOD_TASK[1])
    d.drawing(*G.pipeline(), "Flow from hourly demand through four time blocks to forecasters, errors, intervals and evaluation")
    cap("Figure 1. Study design. Forecasters are fitted on the training and validation blocks, errors are collected on the calibration block, and intervals are scored on the test block.")
    d.h("4.2 Hybrid quantum model and simulated noise", 2)
    P(F.METHOD_Q[0], after=2); d.eq(F.EQ_MODEL, 2); P(F.METHOD_Q[1])
    d.drawing(*G.circuit(), "Four qubit circuit with encoding rotations, trainable rotations and a ring of CNOT gates between a linear encoder and decoder")
    cap("Figure 2. Hybrid model. Each layer re-uploads the four angles, applies trainable rotations and entangles the qubits in a ring.")
    P(F.METHOD_Q[2], after=2); d.eq(F.EQ_NOISE, 3); P(F.METHOD_Q[3]); P(X["simcost"])
    d.h("4.3 Classical comparators and ablations", 2); P(F.METHOD_C[0])
    cap("Table 2. Models, selected settings and training time (mean ± standard deviation over five seeds)", True)
    d.table(*tb["models"], [3.6, 2.1, 3.5, 3.5, 2.2, 2.4], size=9, left=1, note=X["n_models"])
    d.h("4.4 Conformal intervals", 2)
    P(F.METHOD_CP[0], after=2); d.eq(F.EQ_SPLIT, 4); P(F.METHOD_CP[1], after=2); d.eq(F.EQ_ACI, 5); P(F.METHOD_CP[2])
    d.h("4.5 Metrics and tests", 2); P(F.METRICS[0], after=2); d.eq(F.EQ_WINK, 6); P(F.METRICS[1]); P(F.METRICS[2])
    d.h("5. Experimental Setup"); d.h("5.1 Data", 2)
    for t in F.DATA: P(t)
    cap("Table 3. Chronological blocks and scored hours", True); d.table(*tb["data"], [2.2, 3.6, 2, 3.4, 2.1, 3.4], left=2, note=X["n_data"])
    d.h("5.2 Tuning, training and stress tests", 2)
    P(F.SETUP[0]); P(X["tunecheck"])
    for t in F.SETUP[1:]: P(t)
    d.h("6. Results"); d.h("6.1 Point accuracy (RQ1)", 2)
    for t in X["r1"]: P(t)
    d.chart(ch["mase"], 6.4); cap(X["f3"])
    cap("Table 4. Test-year point accuracy (mean ± standard deviation over five seeds)", True)
    d.table(*tb["point"], [1.6, 4, 2.3, 2.3, 2.8, 2.2, 1.9], left=2, size=9, rules=(7,), bold_rows=(5, 12), note=X["n_point"])
    d.h("6.2 Ablations (RQ1)", 2)
    for t in X["r2"]: P(t)
    cap("Table 5. Ablations: MASE (mean ± standard deviation over five seeds) and 90% ACI intervals", True)
    d.table(*tb["ablation"], [3.6, 2.2, 2.6, 2.0, 1.6, 2.6, 2.0, 1.6], size=9, left=1, note=X["n_abl"])
    d.h("6.3 Coverage and width (RQ2)", 2)
    for t in X["r3"][:2]: P(t)
    for lv, n in ((90, 6), (95, 7)):
        cap(f"Table {n}. Intervals at the {lv}% level over the test year (means over seeds)", True)
        d.table(*tb[f"int{lv}"], [1.7, 3.9, 2.0, 1.6, 1.7, 2.0, 1.6, 1.7], left=2, size=9, rules=(6,), bold_rows=(5, 11), note=X[f"n_int{lv}"])
    P(X["r3"][2]); d.chart(ch["month"], 7.2); cap(X["f4"])
    for t in X["r3"][3:-1]: P(t)
    d.chart(ch["hour"], 7.2); cap(X["f5h"]); P(X["r3"][-1])
    d.h("6.4 Simulated quantum noise (RQ3)", 2)
    for t in X["r4"]: P(t)
    d.chart(ch["noise"], 8.0); cap(X["f5"])
    cap("Table 8. Hybrid model under simulated noise, 90% intervals (means over seeds)", True)
    d.table(*tb["noise"], [1.7, 1.2, 1.3, 1.4, 2.2, 1.5, 2.2, 1.5, 2.2, 1.5], left=1, size=8.5, rules=(7,), note=X["n_noise"])
    d.h("6.5 Demand shift (RQ3)", 2)
    for t in X["r5"]: P(t)
    cap("Table 9. Coverage (%) of 90% intervals after an imposed demand shift on 1 June 2026 (means over seeds)", True)
    d.table(*tb["shift"], [1.65, 1.85, 1.3, 1.2, 1.2, 1.2, 1.2, 2.7, 1.3, 1.3, 1.7, 1.7], left=2, size=8.5, rules=(4,), note=X["n_shift"])
    d.h("7. Discussion for Grid Operators")
    for t in X["discussion"]: P(t)
    d.h("8. Limitations")
    for t in X["limits"]: P(t)
    d.h("9. Conclusion")
    for t in X["conclusion"]: P(t)
    d.h("Data and Code Availability"); P(X["avail"])
    d.h("References")
    for n, r in C.list(): d.p(f"[{n}]\t{r}", align=L.AL.LEFT, after=2, indent=0.9)
    d.save(OUT / "chapter.docx"); print("saved")


if __name__ == "__main__":
    main()
