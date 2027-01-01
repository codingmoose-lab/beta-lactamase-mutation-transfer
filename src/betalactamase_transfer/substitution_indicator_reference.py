"""Fit a substitution-indicator Ridge reference on the source assay.

The additive reference in ``source_full_position_baselines`` gives the original
and the replacement amino acid separate terms and carries no term for the pair,
so it cannot represent a substitution. This module fits a Ridge model on one
indicator per ordered amino-acid pair, on the same source-position folds and
the same penalty grid, and compares it with the additive reference and with the
shrunken substitution mean on identical held-out substitutions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from scipy.stats import spearmanr

from .position_withheld_homologue_baselines import fold_for_positions
from .source_full_position_baselines import (
    AMINO_ACIDS,
    DIRECTIONS,
    alpha_selection,
    digest,
    load_data,
    matrix,
    predict_reference,
    prepare_direction,
    ridge_fit,
)
from .source_position_withheld_esmc import RIDGE_PENALTIES, source_cv_fold

MODEL = "source_assay_substitution_indicator_ridge"
ADDITIVE = "source_assay_identity_ridge"
SUBSTITUTION_MEAN = "source_assay_substitution_mean"
ORDERED_PAIRS = tuple(
    f"{wild}{mutant}"
    for wild in AMINO_ACIDS
    for mutant in AMINO_ACIDS
    if wild != mutant
)


class SubstitutionIndicatorError(ValueError):
    """An amino-acid pair encoding or source-position fold check failed."""


def substitution_matrix(frame: pd.DataFrame) -> np.ndarray:
    """One intercept column and one indicator for each ordered amino-acid pair."""
    wild = frame.wild_type.to_numpy(str)
    mutant = frame.mutant.to_numpy(str)
    if not np.isin(wild, list(AMINO_ACIDS)).all():
        raise SubstitutionIndicatorError("Unexpected wild-type residue")
    if not np.isin(mutant, list(AMINO_ACIDS)).all():
        raise SubstitutionIndicatorError("Unexpected mutant residue")
    pairs = np.char.add(wild, mutant)
    columns = [np.ones(len(frame), dtype=float)]
    columns.extend((pairs == pair).astype(float) for pair in ORDERED_PAIRS)
    return np.column_stack(columns)


def substitution_ridge_fit(train: pd.DataFrame, alpha: float) -> np.ndarray:
    """Penalised least squares with a free intercept, as the additive model uses."""
    if not np.isfinite(alpha) or alpha <= 0:
        raise SubstitutionIndicatorError("Ridge penalty must be positive")
    x = substitution_matrix(train)
    y = train.score_analysis.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise SubstitutionIndicatorError("Non-finite Ridge fitting inputs")
    penalty = np.eye(x.shape[1], dtype=float) * np.sqrt(alpha)
    penalty[0, 0] = 0.0
    coefficients, _, _, _ = lstsq(
        np.vstack((x, penalty)),
        np.concatenate((y, np.zeros(x.shape[1], dtype=float))),
        lapack_driver="gelsy",
        check_finite=True,
    )
    if not np.isfinite(coefficients).all():
        raise SubstitutionIndicatorError("Ridge fitting returned non-finite values")
    return coefficients


def substitution_alpha_selection(
    train: pd.DataFrame, alphas: tuple[float, ...] = RIDGE_PENALTIES
) -> tuple[float, list[dict]]:
    """Select the penalty on three source-position-disjoint inner folds."""
    sites = sorted(set(train.assay_position.astype(str)))
    if len(sites) < 6:
        raise SubstitutionIndicatorError("Too few source positions for inner CV")
    role = train.assay_position.astype(str).map(
        {site: source_cv_fold(site) for site in sites}
    )
    if role.nunique() != 3:
        raise SubstitutionIndicatorError("Source fitting positions omit a CV fold")
    records = []
    for alpha in alphas:
        total, count = 0.0, 0
        for fold in range(3):
            fitted = train.loc[role.ne(fold)]
            validated = train.loc[role.eq(fold)]
            if fitted.empty or validated.empty:
                raise SubstitutionIndicatorError("Empty source inner-CV fold")
            beta = substitution_ridge_fit(fitted, alpha)
            estimate = np.einsum(
                "ij,j->i", substitution_matrix(validated), beta, optimize=False
            )
            if not np.isfinite(estimate).all():
                raise SubstitutionIndicatorError("Non-finite source CV predictions")
            total += float(
                np.abs(estimate - validated.score_analysis.to_numpy(float)).sum()
            )
            count += len(validated)
        mean_error = total / count
        if not np.isfinite(mean_error):
            raise SubstitutionIndicatorError("Non-finite source CV MAE")
        records.append(
            {"alpha": float(alpha), "source_cv_mae": mean_error, "source_cv_rows": count}
        )
    best = min(records, key=lambda item: (item["source_cv_mae"], item["alpha"]))
    return float(best["alpha"]), records


def paired_interval(
    predictions: pd.DataFrame,
    better: str,
    worse: str,
    repetitions: int,
    label: str,
) -> dict:
    """Grouped bootstrap over homologous positions, as elsewhere in the study."""
    y = predictions.target_effect.to_numpy(float)
    gain = np.abs(y - predictions[worse].to_numpy(float)) - np.abs(
        y - predictions[better].to_numpy(float)
    )
    if not np.isfinite(gain).all():
        raise SubstitutionIndicatorError("Non-finite paired prediction errors")
    groups = predictions.homologue_position_id.astype(str).to_numpy()
    indices = [np.flatnonzero(groups == p) for p in sorted(set(groups))]
    rng = np.random.default_rng(
        int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)
    )
    values = []
    for _ in range(repetitions):
        picked = np.concatenate(
            [indices[j] for j in rng.integers(len(indices), size=len(indices))]
        )
        values.append(float(gain[picked].mean()))
    low, high = (float(v) for v in np.quantile(values, [0.025, 0.975]))
    return {
        "comparison": label,
        "n_substitutions": len(predictions),
        "n_homologue_positions": len(indices),
        "mae_difference": float(gain.mean()),
        "mae_difference_ci_lower": low,
        "mae_difference_ci_upper": high,
        "bootstrap_repetitions": repetitions,
    }


def run(root: Path, output: Path, repetitions: int = 10000) -> dict:
    """Compare substitution-indicator, additive and substitution-mean references."""
    if repetitions < 100:
        raise SubstitutionIndicatorError("At least 100 grouped bootstrap repetitions")
    paired, dms, hashes = load_data(root)
    blocks, selection = [], []
    for direction in DIRECTIONS:
        target, source, assay = prepare_direction(paired, dms, direction)
        fold_map = fold_for_positions(target.homologue_position_id)
        role = target.homologue_position_id.astype(str).map(fold_map).to_numpy(int)
        for fold in range(5):
            heldout = role == fold
            excluded = set(target.loc[heldout, "assay_position"])
            fit = ~source.assay_position.isin(excluded)
            if not heldout.any() or not fit.any():
                raise SubstitutionIndicatorError("Empty source or target fold")
            if set(source.loc[fit, "assay_position"]) & excluded:
                raise SubstitutionIndicatorError(
                    "Held-out source position entered fitting"
                )
            train = source.loc[fit]
            test = target.loc[heldout, ["wild_type", "mutant", "assay_position"]]

            alpha, records = substitution_alpha_selection(train)
            beta = substitution_ridge_fit(train, alpha)
            indicator = np.einsum(
                "ij,j->i", substitution_matrix(test), beta, optimize=False
            )
            additive_alpha, _ = alpha_selection(train, alphas=RIDGE_PENALTIES)
            additive_beta = ridge_fit(train, additive_alpha)
            additive = np.einsum(
                "ij,j->i", matrix(test), additive_beta, optimize=False
            )
            reference = predict_reference(train, test, additive_alpha)

            block = target.loc[
                heldout,
                [
                    "direction",
                    "homologue_position_id",
                    "target_observation_id",
                    "target_effect",
                    "minimum_score_class",
                ],
            ].copy()
            block["heldout_fold"] = fold
            block[MODEL] = indicator
            block[ADDITIVE] = additive
            block[SUBSTITUTION_MEAN] = reference[SUBSTITUTION_MEAN]
            blocks.append(block)
            for item in records:
                selection.append(
                    {
                        "direction": direction,
                        "heldout_fold": fold,
                        "source_assay_id": assay,
                        "selected_alpha": alpha,
                        "additive_selected_alpha": additive_alpha,
                        "observed_substitution_pairs": int(
                            train.groupby(["wild_type", "mutant"]).ngroups
                        ),
                        **item,
                    }
                )

    frame = pd.concat(blocks, ignore_index=True)
    if len(frame) != 3026 or frame.duplicated(
        ["direction", "target_observation_id"]
    ).any():
        raise SubstitutionIndicatorError(
            "Expected 1,513 target predictions in each direction"
        )

    metrics, comparisons = [], []
    for direction, subset in frame.groupby("direction", sort=True):
        for population in ("all_shared_wild_type_pairs", "both_above_minimum"):
            part = (
                subset
                if population == "all_shared_wild_type_pairs"
                else subset.loc[subset.minimum_score_class.eq("both_above_minimum")]
            )
            if part.empty:
                raise SubstitutionIndicatorError("Empty substitution population")
            y = part.target_effect.to_numpy(float)
            for model in (MODEL, ADDITIVE, SUBSTITUTION_MEAN):
                estimate = part[model].to_numpy(float)
                metrics.append(
                    {
                        "direction": direction,
                        "population": population,
                        "model_id": model,
                        "n_substitutions": len(part),
                        "mae": float(np.abs(y - estimate).mean()),
                        "spearman": float(spearmanr(y, estimate).statistic),
                    }
                )
            for better, worse, name in (
                (MODEL, SUBSTITUTION_MEAN, "indicator_ridge_minus_substitution_mean"),
                (MODEL, ADDITIVE, "indicator_ridge_minus_additive_ridge"),
            ):
                comparisons.append(
                    {
                        "direction": direction,
                        "population": population,
                        **paired_interval(
                            part,
                            better,
                            worse,
                            repetitions,
                            f"{direction}|{population}|{name}",
                        ),
                    }
                )

    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "substitution_indicator_predictions.csv", index=False)
    pd.DataFrame(selection).to_csv(
        output / "substitution_indicator_source_cv.csv", index=False
    )
    pd.DataFrame(metrics).to_csv(
        output / "substitution_indicator_metrics.csv", index=False
    )
    pd.DataFrame(comparisons).to_csv(
        output / "substitution_indicator_paired_comparisons.csv", index=False
    )
    result = {
        "method": "source_position_heldout_five_fold_cv",
        "model_id": MODEL,
        "compared_with": [ADDITIVE, SUBSTITUTION_MEAN],
        "indicator_columns": len(ORDERED_PAIRS),
        "penalty_candidates": list(RIDGE_PENALTIES),
        "prediction_count": len(frame),
        "target_effects_used_for_fitting": False,
        "bootstrap_repetitions": repetitions,
        "input_sha256": hashes,
    }
    (output / "substitution_indicator_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result
