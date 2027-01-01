# Hidden-state selection inside the outer position folds

`source_position_withheld_esmc` holds the ESM-C hidden-state index at 36 and
selects only the Ridge penalty inside the five outer position folds, so the
reported performance is conditional on that layer. The stored embeddings carry
all four quarter-depth indices, 9, 18, 27 and 36, which were fixed before any
outcome-based selection, so both can be chosen together at no extra extraction
cost.

## What it does

For each direction and each of the five outer folds, the module drops every
source row at a held-out homologous position, then searches the four hidden
states against the eleven penalties on the same three source-position inner
folds that the study already uses. The pair with the lowest source cross-
validation mean absolute error wins, ties broken by the lower index and then
the lower penalty. The chosen setting predicts the held-out target
substitutions. Target measurements enter only at scoring.

## Outputs

| File | Holds |
| --- | --- |
| `hidden_state_selection_predictions.csv` | 3,026 predictions with the index chosen in their fold |
| `hidden_state_selection_source_cv.csv` | Source cross-validation error for each index and penalty in each fold |
| `hidden_state_selection_by_fold.csv` | The index and penalty each fold selected |
| `hidden_state_selection_counts.csv` | How often each index was chosen, by direction |
| `hidden_state_selection_comparisons.csv` | Model against identity reference, grouped bootstrap |
| `hidden_state_selection_summary.json` | Settings, counts and input checksums |

## Reading the result

If index 36 is chosen in most folds and the comparison values move little, the
conditionality disappears and the Methods need no statement about a layer fixed
outside the folds. If another index is chosen, the selected-index result is the
one to report, and the difference from the fixed-layer result is itself worth
stating.

## Cost

Four indices against eleven penalties over three inner folds, for five outer
folds in each of two directions: 1,320 ridge fits on about 4,700 rows by 1,152
columns. Expect tens of minutes on a laptop.
