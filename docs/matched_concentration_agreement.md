# Agreement at one ampicillin concentration

The paired comparison uses NDM-1 at 256 micrograms per millilitre and VIM-2 at
128, so part of any disagreement could follow from the concentration rather
than from the enzymes. The manuscript lists this as a limitation in several
places. The 2022 VIM-2 series measured ampicillin at 256 micrograms per
millilitre at 37 degrees, with 5,015 records, so the comparison can be made at
one concentration.

## What it does

Repeats the paired comparison twice: once as published, with VIM-2 at 128, and
once with VIM-2 at 256. Both use the same positions that carry the same
wild-type residue in both enzymes. The module reports the three correlations
the study reports, with grouped bootstrap intervals over positions, and the
shift between the two settings.

## Outputs

| File | Holds |
| --- | --- |
| `matched_concentration_agreement.csv` | The three correlations under both settings, with intervals |
| `matched_concentration_pairs_*.csv` | The paired substitutions behind each setting |
| `matched_concentration_summary.json` | Shifts, settings and input checksums |

## Reading the result

If the correlations move little, a caveat that recurs through the manuscript
becomes one sentence and the main result is stronger. If they move a great
deal, the concentration mismatch is doing real work and the paired comparison
should be reported at one concentration.
