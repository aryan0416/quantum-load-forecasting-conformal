# How Reliable Are Quantum-Enhanced Load Forecasts?

Code, data and chapter for "How Reliable Are Quantum-Enhanced Load Forecasts? Conformal Prediction Intervals for Hybrid Quantum-Classical Models in Smart Energy Networks".

Authors: Aryan Dahiya and Raghav Mehra, Apex Institute of Technology, Chandigarh University, Mohali, India

## Reproduce

Python 3.13, CPU only. `pandoc` must be installed (it converts the equations).

```
pip install -r requirements.txt
./run_all.sh
```

A full run took about 40 minutes on four CPU cores. To rebuild only the tables, charts and chapter from the saved predictions, run `python src/evaluate.py`, `python src/shift.py` and `python src/chapter.py`.

## Contents

| Path | Content |
|---|---|
| `chapter/chapter.docx` | The chapter, with native tables, equations, diagrams and charts |
| `data/demand.csv` | Hourly demand for ISO New England (ISNE) and ERCOT (ERCO), Oct 2021 to Nov 2026 |
| `src/data.py` | Download, cleaning, features, splits |
| `src/models.py`, `src/train.py` | Models, tuning, final fits, noisy evaluation |
| `src/conformal.py`, `src/evaluate.py` | Intervals, metrics, tests |
| `src/shift.py` | Demand-shift stress test on modified test data |
| `src/checks.py` | Leakage, simulator and coverage checks |
| `src/chapter.py`, `src/text_*.py`, `src/docxlib.py`, `src/diagrams.py`, `src/refs.py` | Chapter build; quoted results are read from `results/` |
| `results/` | All results as CSV, plus predictions and trained weights |
| `figures/` | Source data of every chart as CSV |
| `literature.csv` | Sources, what was opened, and status |
| `DECISIONS.md`, `PROGRESS.md` | Design decisions and status |

## Data

EIA Form 930 hourly demand, from the Public Utility Data Liberation (PUDL) project, release v2026.12.0, Catalyst Cooperative, CC-BY-4.0. `data/demand.csv` is an extract (two regions, selected columns and dates). The code is under the licence in `LICENSE`.
