# Sequence against structure by distance to the catalytic zinc

The study compares sequence and structural inputs over whole proteins and finds
no consistent gain from structure. A protein-wide average can hide a gain that
exists only away from the active site. Dhakal and colleagues report such a
pattern for TEM-1 and none for VIM-2. Every position already carries a C-alpha
distance to the catalytic zinc centroid, so the comparison can be made in
bands with no new fitting.

## What it does

Joins the saved structure-matched predictions to the residue features, labels
each row by distance band, and reports mean absolute error and rank agreement
for each model in each band, with paired differences and grouped bootstrap
intervals over positions. Bands follow the thresholds Dhakal and colleagues
use, under 8 angstroms, 8 to 20, and past 20, so the two studies can be read
side by side.

## Outputs

| File | Holds |
| --- | --- |
| `catalytic_distance_band_metrics.csv` | MAE and Spearman for each model in each band |
| `catalytic_distance_band_comparisons.csv` | Paired sequence-minus-structure error, by band |
| `catalytic_distance_summary.json` | Band edges, models present and input checksums |

## If the paired table comes back empty

The model identifiers in the saved predictions may differ from the defaults.
The summary lists `models_present`: pass two of those with `--sequence-model`
and `--structure-model`.
