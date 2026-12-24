# CRSC: Causal Residual-State Correction

CRSC corrects forecasts as observations arrive while keeping the baseline forecaster fixed. At each forecast origin, the method updates the residual state from available feedback and applies the same operating-state constraints to the baseline and corrected forecasts.

[Reproduce the results](#reproduce-the-paper-results) · [Plot the examples](#visualization) · [Find a figure or table](docs/paper_artifact_map.md)

## Framework

![Fig. 1. How CRSC combines archived forecasts, observation feedback, correction strength and operating-state constraints.](docs/figures/framework.png)

## Data Sources

| Dataset | Forecasting task | Provider file |
| --- | --- | --- |
| [Equinor Volve field data](https://www.equinor.com/energy/volve-data-sharing) | Daily oil production at four wells, 1-, 7- and 14-day horizons | `Volve_production_data.xlsx` |
| [Hill of Towie wind farm SCADA data](https://doi.org/10.5281/zenodo.14870023) | Wind power at three turbines, 10-min and 1-h horizons | `2016.zip` |

The [archived streams](results/streams/) include forecasts, matched observations and timestamps for replay. Download the provider files only to refit the baseline forecasters or redraw the data splits. See the [data guide](data/README.md) for the directory layout.

<details>
<summary>Fig. 2. Volve: daily oil production and chronological splits</summary>

![F-12 oil production and five validation folds above the training cutoffs and test periods for all four wells.](docs/figures/volve_data_split.png)

</details>

<details>
<summary>Fig. 3. Hill of Towie: wind-power input and chronological splits</summary>

![T01 power input, the February to March boundary, and training and test periods for both forecast horizons.](docs/figures/wind_data_split.png)

</details>

## Forecasting Examples

**Fig. 5. Seven-day Transformer forecasts at four Volve wells.** Lines show observations and mean forecasts across five seeds. Shading spans one sample standard deviation on either side of each mean forecast. The strip below each well shows the mean correction strength on the same target dates.

![Observed production, baseline forecasts and adaptive residual Kalman filter forecasts for F-1 C, F-11, F-12 and F-14.](docs/figures/forecast_comparison.png)

## Operating-State Constraints

**Fig. 9. Shut-in gating at well F-12.** The well shut down on 13 August 2016. Gating first constrained the 1-day forecast to zero for 14 August and the 7-day forecast for 20 August. The right column shows forecasts without gating.

![One-day and seven-day Transformer forecasts with and without shut-in gating at F-12.](docs/figures/operating_state_gating.png)

## Reproduce the Paper Results

Run the following commands from the repository root with Python 3.12. The replay covers 180 Volve and 54 wind-power evaluation units and requires no provider downloads or model training.

```bash
python -m pip install -r requirements.txt
python reproduce.py --all
```

To run selected analyses, repeat `--task` as needed:

```bash
python reproduce.py --task metrics --task primary --task comparisons
python reproduce.py --task diagnostics --task feedback --task gating
```

Available tasks are `tests`, `metrics`, `primary`, `comparisons`, `volve-ewma`, `feedback`, `diagnostics`, `robustness`, `gating`, and `benchmark`. The meanings, outputs, reference files, and links to manuscript tables and figures are listed in [`docs/reproduction.md`](docs/reproduction.md) and [`docs/paper_artifact_map.md`](docs/paper_artifact_map.md).

Recomputed files are written to the ignored `outputs/` directory. The reference files under `results/` are read-only inputs. The evaluation reports RMSE, MAE, WAPE, MAPE, and P95AE, computing each metric per evaluation unit before equal-weight aggregation.

The fixed-strength Volve KF/EWMA comparison across all nine model-horizon cases can also be checked separately:

```bash
python reproduce.py --task volve-ewma
```

This replays the selected EWMA settings and verifies the reported 7/9 RMSE ordering and the 14-day RMSE differences of 5.05 and 3.90. See the [reference-data provenance](docs/volve_ewma.md).

## Visualization

The five previews above come from the manuscript figures. To redraw Figs. 5 and 9 from the archived streams, run:

```bash
python -m pip install -r requirements-plot.txt
python -m visualization.plot_forecasts
python -m visualization.plot_gating
```

To redraw Figs. 2 and 3, place the [provider files](data/README.md) under `data/raw/` and run:

```bash
python -m visualization.plot_data_splits
```

Use `--dataset volve` or `--dataset wind` to draw just one split, and `--raw PATH` to specify another data root. The scripts write PNG and PDF files to `outputs/figures/`. Fig. 1 is a conceptual diagram supplied as [artwork](docs/figures/framework.png).

## Refit Baseline Forecasters

Install the additional training dependencies, place the provider data at the documented paths, and validate the inputs:

```bash
python -m pip install -r requirements-train.txt
python -m crsc.train --check-inputs
python -m crsc.train --unit oil_11_transformer_7_1001_0 --device cuda
```

Use `--raw PATH` to specify a different root with the same relative filenames. Omit `--unit` to fit all listed evaluation units. Original training used GPU hardware; `--device cpu` is available, but library versions and hardware can change fitted predictions. This command applies the archived selected configurations and training budgets; it does not repeat the historical hyperparameter search. New predictions are written under `outputs/refitted/`.

## Repository Layout

```text
configs/       selected settings, stream metadata, and fitted learner weights
crsc/          reusable preprocessing, forecaster, correction, and evaluation code
experiments/   paper analysis and reproduction commands
visualization/ scripts for data splits, forecast comparisons and shut-in gating
data/          provider source and local data layout instructions
results/       archived forecast streams and final reference results
docs/          reproduction protocol and manuscript artifact map
docs/figures/  five manuscript previews for this page
tests/         focused tests of timing, feedback, and prefix invariance
reproduce.py   unified command-line entry point
```

## Citation

Software citation metadata are provided in [CITATION.cff](CITATION.cff).

## License

The CRSC software is licensed under the [MIT License](LICENSE). Dataset use
remains subject to the original providers' terms; see [data/README.md](data/README.md).
