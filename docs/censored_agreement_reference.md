# Reference values for the above-minimum agreement

Agreement between equivalent substitutions falls from 0.663 across all paired
measurements to 0.310 among pairs above the common lower bound in both enzymes.
Part of that fall follows from the bound and from keeping only pairs that clear
it in both enzymes. Without a reference value, 0.310 supports neither reading
the Discussion offers.

## Three quantities

**Gaussian copula with the measured margins.** Each draw is a permutation of
the measured values, so both marginal distributions and the number of values at
the bound are exactly those of the data; only the pairing changes. One
dependence term is calibrated so the simulated all-pairs Spearman matches the
measured one. Anything above that single term is removed, so the above-bound
correlation this gives is what the bound and the double selection alone would
produce.

**Censored bivariate normal.** Maximum likelihood for a bivariate normal
censored at the bound, then simulation at the measured number of pairs. This
assumes normality before censoring, which the copula reference does not.

**Reliability ceiling.** The reported replicate standard errors give each
assay's reliability above the bound, and their geometric mean is the largest
correlation the two assays could show if the substitutions agreed perfectly.
Disattenuation applies to the Pearson correlation.

Both references resample whole homologous positions and repeat the whole
procedure, refitting each time, so their intervals carry the uncertainty in the
fitted dependence and not only simulation noise. On synthetic data from a known
censored bivariate normal, both point estimates are unbiased and both intervals
covered the truth in 12 of 12 independent datasets.

## Outputs

| File | Holds |
| --- | --- |
| `censored_agreement_reference.csv` | Measured values, both references and the ceiling, in one table |
| `censored_agreement_reference_summary.json` | Fitted parameters, intervals and input checksums |

## Reading the result

If 0.310 sits below both references, functional variants agree less than the
bound and the selection alone would produce, which is evidence of real
background dependence. If it sits between them, the reading depends on which
model of the score distribution holds, and that should be said. If it sits near
the reliability ceiling, measurement error in the two assays accounts for most
of the remaining gap.
