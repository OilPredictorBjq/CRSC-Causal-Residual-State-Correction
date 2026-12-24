# Volve EWMA Comparison: Scope and Provenance

## Reproduce

Run from the repository root after installing `requirements.txt`:

```bash
python reproduce.py --task volve-ewma
```

The task is also included in `python reproduce.py --all`. It uses the archived streams and existing correction engine; it requires no provider downloads, baseline fitting or parameter selection. Recomputed results are written only to `outputs/`.

## Scope

This comparison evaluates residual KF and EWMA with correction strength fixed at one, under the same archived operating-state constraints. It covers three baseline forecasters and three horizons, with four wells and five evaluation seeds per case: 180 well-seed units in total. RMSE and MAE are computed separately for each unit and then averaged with equal weights across the 20 units in each case. The adaptive output of the replay engine is not used for this comparison.

The selected settings are in `configs/volve_ewma.json`; the KF settings remain in `configs/corrections.json`. These are retained final settings, not settings selected by this reproduction command.

| Forecaster | 1-day alpha | 7-day alpha | 14-day alpha |
| --- | ---: | ---: | ---: |
| Transformer | 0.05 | 0.05 | 0.05 |
| LSTM | 0.05 | 0.05 | 0.05 |
| XGBoost | 0.10 | 0.10 | 0.05 |

## Files and Checks

| File | Contents |
| --- | --- |
| `results/comparisons/volve_ewma_units.csv` | 180 unit-level baseline, fixed-KF and fixed-EWMA RMSE/MAE results and sample counts |
| `results/comparisons/volve_ewma_cases.csv` | Nine equal-weight case summaries, both metric differences and the RMSE ordering |
| `results/comparisons/volve_ewma_predictions.csv.gz` | 24,120 retained fixed-EWMA scored forecasts for the six 1-/14-day cases |
| `results/provenance/volve_ewma.json` | Source identifiers, original completion timestamps, hashes and alignment checks |
| `experiments/volve_ewma.py` | Replay, unit-score checks, trajectory checks and reported-value checks |
| `tests/test_volve_ewma.py` | Coverage, fixed-output selection, aggregation and reference-consistency tests |

The prediction file contains `id`, `issue`, `target` and `ewma`. Identifiers map to `configs/streams.csv`, timestamps are UTC nanoseconds, and predictions use the same oil-production target units as the archived streams. Observations and baseline forecasts already reside in `results/streams/oil_evaluation.csv.gz` and are not duplicated in this file.

Replay checks cover all 180 unit scores. The 24,120 trajectory checks cover only the 120 newly archived 1-/14-day EWMA units. The 60 seven-day EWMA unit scores are checked against the pre-existing `results/comparisons/A_units.csv` (Volve, EWMA, fixed), and seven-day alpha values are cross-checked against `configs/comparison_filters.json`. Baseline and fixed-KF unit references remain those in `results/unit_metrics.csv`, where `original` denotes fixed strength.

The numerical tolerance for replay comparisons is an absolute `1e-7` with zero relative tolerance. The reported differences below are absolute RMSE differences, not percentages.

| Forecaster | Horizon (days) | KF RMSE | EWMA RMSE | EWMA minus KF |
| --- | ---: | ---: | ---: | ---: |
| Transformer | 1 | 32.126383 | 32.175935 | 0.049553 |
| LSTM | 1 | 32.547841 | 32.108150 | -0.439692 |
| XGBoost | 1 | 34.325238 | 34.325982 | 0.000744 |
| Transformer | 7 | 65.940992 | 67.076218 | 1.135226 |
| LSTM | 7 | 50.098026 | 50.193086 | 0.095060 |
| XGBoost | 7 | 61.659201 | 61.776523 | 0.117322 |
| Transformer | 14 | 75.874372 | 80.922635 | 5.048263 |
| LSTM | 14 | 73.354837 | 77.256514 | 3.901676 |
| XGBoost | 14 | 85.135035 | 82.653869 | -2.481166 |

KF has lower macro RMSE in 7/9 cases. EWMA has lower macro RMSE for 1-day LSTM and 14-day XGBoost. The 14-day Transformer and LSTM differences round to 5.05 and 3.90, respectively. The 1-day XGBoost difference is approximately 0.000744; it contributes to the numerical count but does not establish a meaningful or statistically significant advantage. Both RMSE and MAE remain available in the reference tables.

## Source Provenance

The 1-day and 14-day EWMA records were extracted from the retained final-result groups `h1_{model}_evaluation` and `h14_{model}_evaluation`. Their original runs completed on 28 September 2026 and 27 September 2026, respectively. Original completion timestamps are recorded in UTC in the provenance JSON; they are not the date of this repository supplementation.

Before extraction, every source unit was aligned with the current archive by well, seed, baseline model, horizon, forecast origin and target timestamp. All 24,120 scored observations matched exactly. Baseline and fixed-KF predictions differed by at most `5.684341886080802e-14`, and the source KF settings matched `configs/corrections.json`. This alignment identifies the retained comparison records independently of their file dates. Source hashes identify the exact files used. EWMA selection-unit counts are recorded only where the source manifest includes that field; null indicates an absent metadata field, not a new selection procedure.

The supplementation adds reference material and replay checks. It does not alter the existing baseline, fixed/adaptive results, learned estimators, selected parameters or experiment protocols. It does not rerun the historical hyperparameter search.
