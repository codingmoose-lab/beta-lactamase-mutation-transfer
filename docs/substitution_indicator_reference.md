# Substitution-indicator reference

The additive amino-acid reference in `source_full_position_baselines` carries
one intercept, twenty indicators for the original residue and twenty for the
replacement, and no term for the pair. It cannot represent a substitution, so
it cannot match the shrunken substitution mean it is set beside, which groups
on the pair. A comparison against it does not say whether ESM-C beats a fair
parametric model.

## What it does

Fits a Ridge model on one intercept and 380 indicators, one for each ordered
amino-acid pair, on the same source-position folds and the same penalty grid as
the ESM-C model. A substitution absent from the fitting rows falls back to the
intercept. The module writes the indicator model, the additive model and the
shrunken substitution mean on identical held-out substitutions, with paired
differences and grouped bootstrap intervals over homologous positions.

## Outputs

| File | Holds |
| --- | --- |
| `substitution_indicator_predictions.csv` | Three predictions for each of 3,026 held-out substitutions |
| `substitution_indicator_source_cv.csv` | Penalty selection in each fold, with the number of pairs seen |
| `substitution_indicator_metrics.csv` | MAE and Spearman for each model and population |
| `substitution_indicator_paired_comparisons.csv` | Indicator against substitution mean, and against the additive model |
| `substitution_indicator_summary.json` | Settings and input checksums |

## Reading the result

The comparison that matters for the manuscript is ESM-C against this model,
not against the additive one. Report the indicator model in Table 3 in place of
the additive reference, keep the additive model in the supplement, and drop the
passage about the additive model's penalty boundary: the functional form was
the limitation, not the penalty.
