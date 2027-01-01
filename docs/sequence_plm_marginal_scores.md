# ESM-C scores that use no measurements

The source-position result fits a Ridge model on ESM-C site differences using
measured effects from one enzyme. The representation and the measurements both
contribute and the study does not separate them. A score from the same
checkpoint that uses no measurement at all settles what the measurements added.

## What it does

Reads the masked-language head of `biohub/ESMC-600M` and scores each
substitution as the log probability of the replacement residue minus that of
the original residue at the mutated position. Two forms are written: the
wild-type-marginal score, from one pass over the unchanged sequence, and the
masked-marginal score, which hides the position first and costs one pass for
each position. Nothing is fitted, so there are no folds and no penalty.

The scores are log-probability differences and carry no units on the assay
scale, so no mean absolute error is reported. Rank correlation against the
measured effects, and the area under the ROC curve for identifying
substitutions at the analysis minimum, are on the same footing as the fitted
models and are what Table 3 and Supplementary Table S13 need.

## Outputs

| File | Holds |
| --- | --- |
| `sequence_plm_marginal_scores.csv` | Both scores for each of 3,026 held-out substitutions |
| `sequence_plm_marginal_metrics.csv` | Spearman by population and ROC AUC at the minimum |
| `sequence_plm_marginal_summary.json` | Checkpoint, revision and input checksums |

## Requirements

This is the one analysis here that needs the ESM-C weights, so it needs
`transformers` and `torch` and a network connection the first time. Pass
`--device` to override the automatic choice of cuda, mps or cpu. About 540
forward passes for the masked form, which is a few minutes on a laptop CPU.

## Reading the result

If the label-free ROC AUC is close to 0.858, the source measurements added
little and the claim has to narrow to what ESM-C alone knows. If the fitted
model clearly wins, the transfer result stands on its own and the paper is
considerably stronger for saying so.
