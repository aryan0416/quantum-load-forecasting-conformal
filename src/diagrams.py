"""Editable Word diagrams (native shapes), coordinates in cm."""
B, O, G, N = "E3EEFC", "FDE9DE", "DDF5F0", "F3F3F3"


def pipeline():
    s = []; box = lambda x, y, w, h, t, f: s.append(dict(k="box", at=(x, y, w, h), t=t, fill=f))
    arr = lambda *a: s.append(dict(k="line", at=a, arrow=1))
    box(0, 0, 3.3, 1.5, ["Hourly demand", "ISNE and ERCOT"], N)
    for i, (t, u) in enumerate((("Training", "Dec 2021–Nov 2023"), ("Validation", "Dec 2023–Nov 2024"),
                                ("Calibration", "Dec 2024–Nov 2025"), ("Test", "Dec 2025–Nov 2026"))):
        box(4.1 + i * 3.0, 0, 2.8, 1.5, [t, u], N)
    arr(3.3, .75, 4.1, .75)
    box(4.1, 2.5, 5.8, 1.5, ["Forecasters", "hybrid circuit, matched MLP, swap,", "LSTM, boosting, ridge, naive"], B)
    box(10.1, 2.5, 2.8, 1.5, ["Errors", "|actual − forecast|"], O)
    box(13.1, 2.5, 2.8, 1.5, ["Intervals", "split and adaptive"], O)
    arr(5.5, 1.5, 5.5, 2.5); arr(8.5, 1.5, 8.5, 2.5); arr(11.5, 1.5, 11.5, 2.5); arr(14.5, 1.5, 14.5, 2.5)
    arr(9.9, 3.25, 10.1, 3.25); arr(12.9, 3.25, 13.1, 3.25)
    box(0, 2.5, 3.3, 1.5, ["Stress tests", "circuit noise, demand shift"], G)
    s.append(dict(k="line", at=(3.3, 3.25, 4.1, 3.25), arrow=1, dash=1))
    box(4.1, 5.0, 11.8, 1.0, ["Evaluation", "MAE, RMSE, MASE, coverage, width, Winkler score, training time"], N)
    arr(7, 4.0, 7, 5.0); arr(14.5, 4.0, 14.5, 5.0)
    return s, 15.9, 6.0


def circuit():
    s = []; ys = [.95, 2.05, 3.15, 4.25]
    s.append(dict(k="box", at=(0, .5, 2.2, 4.2), t=["Encoder", "23 inputs to", "4 angles a"], fill=B, size=8))
    s.append(dict(k="rect", at=(3.35, .25, 8.35, 4.6), t=[], c="8A8A8A"))
    s.append(dict(k="text", at=(3.35, 4.9, 8.35, .5), t=["layer repeated L times"], size=8.5))
    for q, y in enumerate(ys):
        s.append(dict(k="line", at=(2.2, y, 12.9, y)))
        s.append(dict(k="text", at=(2.25, y - .5, 1.0, .48), t=["|0⟩"], size=8))
        s.append(dict(k="rect", at=(3.6, y - .35, 1.7, .7), t=[f"RY(a{'₁₂₃₄'[q]})"], fill="FFFFFF", size=8.5))
        s.append(dict(k="rect", at=(5.6, y - .35, 1.8, .7), t=[f"Rot(θ{'₁₂₃₄'[q]})"], fill=O, size=8.5))
        s.append(dict(k="rect", at=(12.0, y - .35, .95, .7), t=["⟨Z⟩"], fill="FFFFFF", size=8.5))
        s.append(dict(k="line", at=(12.95, y, 13.5, y), arrow=1))
    for q in range(4):
        x, t = 8.0 + q * 1.05, (q + 1) % 4; r = .2
        a, b = ys[q], ys[t]; e = b + r if b > a else b - r
        s.append(dict(k="line", at=(x, a, x, e)))
        s.append(dict(k="dot", at=(x - .09, a - .09, .18, .18), fill="404040"))
        s.append(dict(k="dot", at=(x - r, b - r, 2 * r, 2 * r)))
        s.append(dict(k="line", at=(x - r, b, x + r, b)))
    s.append(dict(k="box", at=(13.5, .5, 2.4, 4.2), t=["Decoder", "4 values to", "scaled weekly", "change"], fill=B, size=8))
    return s, 15.9, 5.4
