# Paper Artifact Map

The links below open the five manuscript previews. For plotting dependencies, provider files and output paths, see [Selected Figures](reproduction.md#selected-figures). The remaining figures are indexed by their numerical results.

## Figures

| Manuscript item | Numerical source | Reproduction command or note |
| --- | --- | --- |
| [Fig. 1, CRSC framework](figures/framework.png) | Conceptual diagram | Manuscript artwork |
| [Fig. 2, Volve chronological split](figures/volve_data_split.png) | Volve workbook, `configs/streams.csv` and Volve development and evaluation streams | `python -m visualization.plot_data_splits --dataset volve` |
| [Fig. 3, wind chronological split](figures/wind_data_split.png) | Hill of Towie `2016.zip` and `results/streams/wind_evaluation.csv.gz` | `python -m visualization.plot_data_splits --dataset wind` |
| Fig. 4, Volve relative RMSE changes | `results/unit_metrics.csv`, `results/streams/oil_evaluation.csv.gz` | `python reproduce.py --task metrics` |
| [Fig. 5, Volve forecasts and correction strengths](figures/forecast_comparison.png) | `results/streams/oil_evaluation.csv.gz` | `python -m visualization.plot_forecasts` |
| Fig. 6, wind-power performance | `results/streams/wind_evaluation.csv.gz`, `results/diagnostics/wind_intervals.csv` | `python reproduce.py --task metrics --task diagnostics` |
| Fig. 7, forecast-error and innovation diagnostics | `results/diagnostics/nis.csv` and replayed error diagnostics | `python reproduce.py --task diagnostics` |
| Fig. 8, delayed and missing feedback | `results/comparisons/B_units.csv`, `results/comparisons/B_by_mask.csv` | `python reproduce.py --task feedback` |
| [Fig. 9, shut-in gating](figures/operating_state_gating.png) | Volve development and evaluation streams replayed with and without gating | `python -m visualization.plot_gating` |

For Fig. 9, `python reproduce.py --task gating` separately checks `results/diagnostics/gating.csv` and writes the corrected trajectories to `outputs/gating_curves.csv`. The plotting script reconstructs both baseline and corrected trajectories directly from the archived streams.

## Tables

| Manuscript item | Reference data or configuration | Reproduction command |
| --- | --- | --- |
| Table 1, selected residual-KF variances | `configs/corrections.json` | `python -m crsc.train --check-inputs` validates raw-data alignment; settings are read directly from the config |
| Table 2, Volve performance | `results/case_metrics.csv` | `python reproduce.py --task metrics` |
| Table 3, wind-power performance | `results/case_metrics.csv` | `python reproduce.py --task metrics` |
| Table 4, direct filtering versus residual correction | `results/comparisons/table4_units.csv` | `python reproduce.py --task primary` |
| Table 5, residual-estimator comparison | `results/table5.csv`, `results/comparisons/A_units.csv` | `python reproduce.py --task comparisons` |
| Appendix Table A.6, forecaster settings | `configs/forecasters.json`, `configs/streams.csv` | `python -m crsc.train --check-inputs` |
| Appendix Table A.7, Volve fixed-strength metrics | `outputs/case_scores.csv` filtered to Volve and `output=fixed` | `python reproduce.py --task metrics` |
| Appendix Table A.8, Volve input fields | `crsc/preprocessing.py` | Code reference; raw-data validation uses `python -m crsc.train --check-inputs` |
| Appendix Table B.9, raw-target wind sensitivity | `results/streams/wind_evaluation.csv.gz` | `python reproduce.py --task metrics` |
| Supplementary Tables S1–S5 | `results/unit_metrics.csv`, `results/table5.csv`, `results/comparisons/`, `results/runtime/` | See `docs/reproduction.md` |

## Cross-Horizon Volve KF/EWMA Comparison

`python reproduce.py --task volve-ewma` checks the fixed-strength comparison at all nine model-horizon combinations using `configs/volve_ewma.json`, `configs/corrections.json`, and the archived Volve streams. Reference scores are in `results/comparisons/volve_ewma_units.csv` and `volve_ewma_cases.csv`; retained 1-/14-day EWMA forecasts are in `results/comparisons/volve_ewma_predictions.csv.gz`. The task verifies the reported 7/9 RMSE ordering and the 14-day differences of 5.05 and 3.90. See [scope and provenance](volve_ewma.md).

Run `python reproduce.py --all` to execute the archived result checks and tests in sequence. Recomputed files are written to the ignored `outputs/` directory; reference files under `results/` are read-only inputs.
