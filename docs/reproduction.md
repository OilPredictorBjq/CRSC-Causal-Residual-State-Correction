# Reproduction Guide

Run commands from the repository root with Python 3.12. Install `requirements.txt` for replay, metrics, tests, and diagnostics. Baseline model refitting additionally requires `requirements-train.txt` and the provider datasets documented in `data/README.md`.

## Unified Entry Point

Run the tests and all archived analyses sequentially:

```bash
python reproduce.py --all
```

Choose individual analyses with repeatable `--task` options:

```bash
python reproduce.py --task metrics --task primary
python reproduce.py --task comparisons --task feedback
python reproduce.py --task diagnostics --task robustness --task gating
python reproduce.py --task benchmark
python reproduce.py --task benchmark --measure-runtime
```

`--all` includes the stored timing summary but does not run a machine-specific timing benchmark. Add `--measure-runtime` to measure sequential correction time on the current machine. Timing measurements vary with hardware and software.

## Tasks and Outputs

| Task | What it checks | Main outputs in `outputs/` |
| --- | --- | --- |
| `tests` | Timing boundaries, delayed or missing feedback, shared masks, and prefix invariance | Test report in the terminal |
| `metrics` | Per-unit RMSE, MAE, WAPE, MAPE, and P95AE; equal-weight case summaries; raw-target wind sensitivity | `unit_scores.csv`, `case_scores.csv` |
| `primary` | Baseline, fixed, adaptive, and selected-strength streams; direct-output KF and latest-residual controls | `replay_differences.csv`, `table4.csv` |
| `comparisons` | Six residual estimators and Table 5 values | `A_units.csv`, `estimator_scores.csv`, `table5.csv` |
| `volve-ewma` | Fixed-strength KF/EWMA across nine Volve cases; all 180 unit scores and 24,120 retained 1-/14-day EWMA predictions | `volve_ewma_units.csv`, `volve_ewma_cases.csv`, `volve_ewma_checks.csv` |
| `feedback` | Delayed and randomly missing feedback comparisons | `B_units.csv`, `feedback_masks.csv`, `feedback_conditions.csv` |
| `diagnostics` | Signed errors, autocorrelation, Ljung-Box results, NIS, and paired wind intervals | `errors.csv`, `nis.csv`, `paired_intervals.csv` |
| `robustness` | Future-label perturbations | `fixed_future_labels.csv`, `adaptive_future_labels.csv` |
| `gating` | Shut-in gating ablation | `gating.csv`, `gating_curves.csv` |
| `benchmark` | Archived sequential replay timing summaries | `runtime_medians.csv` |

The feedback comparison evaluates a common mask across baseline seeds for each site and feedback condition. The wind intervals use 3,000 circular moving-block resamples with six consecutive observations per block, both independently and synchronously across turbine-seed series.

## Data Conventions

`configs/streams.csv` maps each stream identifier to its site, baseline forecaster, seed, horizon, split, and residual scale. The `epochs` field is the selected neural training budget or, for wind XGBoost, the tree count. Volve XGBoost uses `n_estimators` in `configs/forecasters.json`. Empty training-budget fields on archived development streams do not mean that a model was fit for zero epochs.

`issue` and `target` are UTC timestamps stored as nanoseconds. Volve horizons are measured in days; wind horizons are measured in 10-minute intervals. Volve state propagation includes calendar dates with no valid forecast. The `score` field identifies evaluation rows, and `reference` is the forecast used to form residuals. Archived `base`, `fixed`, `adaptive`, and `weight` fields are checked by the primary replay. In historical summary files, `original` denotes fixed strength and `calibrated` denotes adaptive strength.

Each Volve case contains four wells and five evaluation seeds; each wind case contains three turbines and three seeds. The nine Volve cases and six wind cases therefore cover 180 and 54 evaluation units. Compute each metric per unit and then average units with equal weights. For relative reductions, divide the case-level means before averaging across cases. MAPE uses targets above `1e-6`; WAPE is undefined when the absolute-target sum is at most `1e-12`.

## Reference Checks

- The archived primary replay covers 234 evaluation streams and checks the reconstructed base, fixed, adaptive, and selected-strength outputs.
- Table 4 uses 60 Volve Transformer units. At the 7-day horizon, the macro-averaged RMSE values are 71.307 for the baseline, 71.551 for direct-output KF, 75.946 for the latest residual, and 65.941 for residual KF.
- Table 5 contains 72 reported entries. Its reference comparison data include 60 oil and 27 wind evaluation units across the six residual estimators.
- The cross-horizon Volve comparison replays fixed-strength KF and EWMA at 1, 7, and 14 days. It checks that KF has lower macro RMSE in 7/9 cases and that the 14-day differences (EWMA minus KF) round to 5.05 for Transformer and 3.90 for LSTM. Both RMSE and MAE are retained; see [provenance and scope](volve_ewma.md).
- The feedback comparison uses 20 oil and nine wind units. Its masks are shared across estimators and baseline seeds at each site and feedback condition.
- Future-label checks cover 1,620 fixed-strength perturbations and 702 adaptive-strength prefix-invariance checks.
- The wind MAE reductions average 8.31% against the clipped target and 8.23% against the raw target.

The archived files under `results/` are inputs to the checks. Recomputed files go to `outputs/`; the reproduction commands do not rewrite the reference files. See the [artifact map](paper_artifact_map.md) for the source of each figure and table.

## Selected Figures

The [five previews](figures/) are PNG exports of the manuscript artwork. Run the plotting commands separately from `reproduce.py --all`. They generate PNG and PDF files under `outputs/figures/` without changing the previews. Fig. 1 is a diagram and has no numerical plotting step.

```bash
python -m pip install -r requirements-plot.txt
python -m visualization.plot_forecasts
python -m visualization.plot_gating
```

- **Fig. 5, `forecast_comparison`:** filter the archived 7-day Volve Transformer streams to scored observations, align five seeds by target date, and compute means and sample standard deviations. The lower strips show the mean adaptive strength.
- **Fig. 9, `operating_state_gating`:** replay the baseline and adaptive residual KF with and without gating for well F-12. Each panel covers 15 July to 11 September 2016. The dashed vertical lines mark the shut-in date and the first target date affected at each horizon.

The split plots require the corresponding [provider files](../data/README.md). The default data root is `data/raw/`. Pass `--raw PATH` to change it. Omitting `--dataset` generates both plots.

```bash
python -m visualization.plot_data_splits --dataset volve
python -m visualization.plot_data_splits --dataset wind
```

- **Fig. 2, `volve_data_split`:** the F-12 curve connects internal gaps by linear interpolation for display only. The five validation folds and scored test intervals come from the archived streams. The training cutoffs come from `configs/streams.csv`.
- **Fig. 3, `wind_data_split`:** the T01 curve shows the historical power input clipped to 0–2,300 kW. Missing inputs are forward-filled, with a training-prefix median for leading gaps. The first scored target is 1 March 2016 at 00:10 UTC.

Neither plot fills missing evaluation targets. The script checks the observed values on the plotted test dates against the archived observations for each dataset.

## Baseline Refitting

`python -m crsc.train --check-inputs` validates the raw-data calendar, targets, and scales without fitting. To refit, provide the original provider data and run `python -m crsc.train --unit ID --device cuda` or omit `--unit` to process all listed evaluation units. The refit command uses the selected configurations and archived training budgets; it does not rerun hyperparameter selection. Refitted forecasts are saved under the ignored `outputs/refitted/` directory and are not substituted for the archived streams used by the reproduction checks.
