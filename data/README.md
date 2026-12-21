# Data Sources

The repository excludes provider-supplied raw datasets. Download them from the original sources and observe the providers' access and reuse terms.

| Dataset | Source | Expected local path |
| --- | --- | --- |
| Equinor Volve field data | [Volve data sharing](https://www.equinor.com/energy/volve-data-sharing) | `data/raw/Volve_production_data.xlsx` |
| Hill of Towie wind-farm SCADA, v1.0.0 | [Dataset record](https://doi.org/10.5281/zenodo.14870023) | `data/raw/hill_of_towie/raw/2016.zip` |

The Volve workbook must contain the `Daily Production Data` sheet. The wind archive is read directly as a ZIP file; keep its original archive structure and filename. The training code reads both files from the paths above. An alternate data root can be supplied with `python -m crsc.train --raw PATH`.

The archived forecast streams in `results/streams/` are included so the correction and evaluation results can be replayed without downloading the provider data or refitting the baseline forecasters. They contain the selected-site records, matched observations, forecast references, and timing information used by the evaluation scripts; they are not copies of the full provider datasets.
