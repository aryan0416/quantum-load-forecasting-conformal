# Decisions

| # | Decision | Reason |
|---|---|---|
| 1 | Angle: calibrated intervals for hybrid load forecasts under circuit noise and demand shift, on real load data, with size-matched classical controls. | Prior work already covers conformal prediction for quantum models (Park & Simeone 2024), ACI under drifting hardware noise (Spencer et al. 2026), 4-qubit hybrid load forecasting (Curiel et al. 2025) and size-matched quantum/classical benchmarks for solar (Moola et al. 2026). None of the sources read combines these on load data. The chapter says exactly that and makes no priority claim. |
| 2 | Data: EIA-930 hourly demand from PUDL release v2026.12.0 (CC-BY-4.0), for ISO New England (ISNE) and ERCOT (ERCO). | Real, public, licensed, reachable. ISNE has stable demand; ERCO has growing demand, which gives a natural shift. Both chosen before any model was run. |
| 3 | Task: forecast each hour 24 h ahead from information up to 24 h before it. | Makes the lag structure and the delayed feedback in ACI explicit. |
| 4 | Splits: train Dec 2021-Nov 2023, validation Dec 2023-Nov 2024, calibration Dec 2024-Nov 2025, test Dec 2025-Nov 2026. | Every block covers whole years, so calibration and test see the same seasons. The last 24 h of each non-test block are purged. |
| 5 | No weather inputs. The balancing authority's own day-ahead forecast is reported as a reference. | No archived weather forecasts were obtained; using observed weather would leak. |
| 6 | Models predict the deviation from the same hour one week earlier. | Removes the slowly growing level, which tree models cannot extrapolate. |
| 7 | 12 tuning configurations for each tuned model, one tuning seed (100), then seeds 0-4 for the final fits. | Comparable budget. |
| 8 | Hybrid depth 2 fixed in advance (125 parameters); matched network 126; classical swap 125. | Keeps the size comparison exact. Depth is an ablation, not a tuned choice. |
| 9 | ACI step 0.005 fixed in advance; sensitivity reported. Errors enter 24 h late. Unbounded intervals are truncated at the largest calibration score and counted. | Matches real availability of outcomes. |
| 10 | Significance: test on daily mean loss differences, HAC lag 7, Holm correction within region and loss. | Hourly errors are strongly autocorrelated. |
| 11 | Missing or implausible demand is filled from one week earlier for use as a lag, and never scored. | Causal and simple. |
| 12 | Work is on branch `chapter-draft`, pushed after each step. | Leaves merging to the author. |
| 13 | Two checks were added after the test results were known: the ACI step-size table and hour-of-day calibration. Both are labelled as such in the chapter. | They answer obvious reader questions but are exploratory. |
| 14 | Parameter p enters after training only. | Represents a model trained in simulation and deployed on a noisy device. |
| 15 | 35 sources are cited and 12 more are logged in `literature.csv` with the reason for leaving them out. | Keeps the list within the planned 25-35. |
| 16 | After an external reading of the draft: 96 extra tuning fits (seeds 101, 102) and 20 retrained models, a feedback-delay check for ACI, and a timing of density-matrix simulation. Reported as added later; main tables unchanged. | They test how far one tuning seed and the 24 h delay explain the results. |
| 17 | Romano et al. (conformalized quantile regression) replaces Kath and Ziel in the reference list. | Keeps the list at 35. |
