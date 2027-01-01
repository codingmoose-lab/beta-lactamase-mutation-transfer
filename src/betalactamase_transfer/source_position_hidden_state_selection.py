"""Select the ESM-C hidden-state index and Ridge penalty inside each outer fold.

The source-position analysis in ``source_position_withheld_esmc`` holds the
hidden-state index at 36 and selects only the Ridge penalty within the outer
position folds. This module selects both together, from the four quarter-depth
indices recorded with the stored embeddings, using the same source-position
inner folds. Target mutation-effect measurements are read only after fitting
and prediction.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .position_withheld_homologue_baselines import fold_for_positions
from .sequence_plm_evaluation import EMBEDDING_HIDDEN_STATE_INDICES, _site_delta
from .sequence_plm_evaluation import _validate_embedding_provenance
from .source_full_position_baselines import (
    DIRECTIONS,
    alpha_selection,
    digest,
    load_data,
    predict_reference,
    prepare_direction,
)
from .source_position_withheld_esmc import (
    EMBEDDINGS,
    REFERENCE,
    RIDGE_PENALTIES,
    PositionWithheldESMCError,
    add_embedding_rows,
    fit_esmc,
    source_cv_fold,
    summarize_positions,
)

CANDIDATE_HIDDEN_STATE_INDICES = EMBEDDING_HIDDEN_STATE_INDICES
MODEL = "esmc_site_delta_source_position_ridge_selected_hidden_state"


class HiddenStateSelectionError(ValueError):
    """A hidden-state candidate set or source-position fold check failed."""


def choose_hidden_state_and_alpha(
    features_by_index: dict[int, np.ndarray],
    scores: np.ndarray,
    source_positions: np.ndarray,
    hidden_state_indices: tuple[int, ...] = CANDIDATE_HIDDEN_STATE_INDICES,
    alphas: tuple[float, ...] = RIDGE_PENALTIES,
) -> tuple[int, float, list[dict[str, float]]]:
    """Choose index and penalty together from three source-position folds.

    The inner folds group source assay positions, so no source position
    contributes to both the fitting and the validation part of a fold. The
    held-out target positions of the outer fold are already absent from every
    row passed in here.
    """
    if not hidden_state_indices:
        raise HiddenStateSelectionError("No hidden-state candidates supplied")
    absent = [i for i in hidden_state_indices if i not in features_by_index]
    if absent:
        raise HiddenStateSelectionError(
            f"Hidden-state features absent for indices: {sorted(absent)}"
        )
    roles = np.asarray([source_cv_fold(str(p)) for p in source_positions])
    if len(set(roles.tolist())) != 3:
        raise HiddenStateSelectionError("Source fitting positions omit a CV fold")
    rows = len(scores)
    for index in hidden_state_indices:
        if len(features_by_index[index]) != rows:
            raise HiddenStateSelectionError(
                f"Hidden-state {index} features and scores differ in length"
            )
    records: list[dict[str, float]] = []
    for index in hidden_state_indices:
        features = features_by_index[index]
        for alpha in alphas:
            error, count = 0.0, 0
            for fold in range(3):
                fit, validate = roles != fold, roles == fold
                if not fit.any() or not validate.any():
                    raise HiddenStateSelectionError("Empty source CV partition")
                estimate = fit_esmc(
                    features[fit], scores[fit], features[validate], alpha
                )
                fold_error = float(np.abs(scores[validate] - estimate).sum())
                if not np.isfinite(fold_error):
                    raise HiddenStateSelectionError("Non-finite source CV error")
                error += fold_error
                count += int(validate.sum())
            mean_error = float(error / count)
            if not np.isfinite(mean_error):
                raise HiddenStateSelectionError("Non-finite source CV MAE")
            records.append(
                {
                    "hidden_state_index": int(index),
                    "alpha": float(alpha),
                    "source_cv_mae": mean_error,
                    "source_cv_rows": count,
                }
            )
    best = min(
        records,
        key=lambda item: (
            item["source_cv_mae"],
            item["hidden_state_index"],
            item["alpha"],
        ),
    )
    return int(best["hidden_state_index"]), float(best["alpha"]), records


def run(root: Path, output: Path, repetitions: int = 10000) -> dict:
    """Repeat the source-position analysis, selecting the index in each fold."""
    if repetitions < 100:
        raise HiddenStateSelectionError("At least 100 grouped bootstrap repetitions")
    paired, dms, hashes = load_data(root)
    directory = root / EMBEDDINGS
    required = (
        "mutation_embedding_index.csv",
        "mutant_site_embeddings.npy",
        "wild_type_residue_embeddings.npy",
        "embedding_summary.json",
        "extraction_summary.json",
    )
    for name in required:
        if not (directory / name).is_file():
            raise HiddenStateSelectionError(f"Required ESM-C file absent: {name}")
    index = pd.read_csv(directory / required[0])
    mutant = np.load(directory / required[1], mmap_mode="r")
    wild_type = np.load(directory / required[2], mmap_mode="r")
    _validate_embedding_provenance(root, index, mutant, wild_type)
    if mutant.shape[1] != len(CANDIDATE_HIDDEN_STATE_INDICES):
        raise HiddenStateSelectionError(
            "Stored embeddings do not carry every candidate hidden state: "
            f"{mutant.shape[1]} of {len(CANDIDATE_HIDDEN_STATE_INDICES)}"
        )
    for name in required:
        hashes[str(EMBEDDINGS / name)] = digest(directory / name)

    predictions: list[pd.DataFrame] = []
    selection: list[dict] = []
    chosen: list[dict] = []
    for direction in DIRECTIONS:
        target, source, assay = prepare_direction(paired, dms, direction)
        source = add_embedding_rows(source, index)
        target_inputs = target[["target_observation_id"]].merge(
            dms[
                [
                    "observation_id",
                    "protein_id",
                    "assay_position",
                    "wild_type",
                    "mutant",
                ]
            ],
            left_on="target_observation_id",
            right_on="observation_id",
            how="left",
            validate="many_to_one",
        )
        identity_columns = ["protein_id", "assay_position", "wild_type", "mutant"]
        if target_inputs[identity_columns].isna().any().any():
            raise HiddenStateSelectionError("Unresolved target mutation identity")
        target_inputs = add_embedding_rows(target_inputs, index)
        if not target_inputs.target_observation_id.eq(
            target.target_observation_id
        ).all():
            raise HiddenStateSelectionError("Target substitution order differs")
        source_features = {
            i: _site_delta(source, mutant, wild_type, hidden_state_index=i)
            for i in CANDIDATE_HIDDEN_STATE_INDICES
        }
        target_features = {
            i: _site_delta(target_inputs, mutant, wild_type, hidden_state_index=i)
            for i in CANDIDATE_HIDDEN_STATE_INDICES
        }
        scores = source.score_analysis.to_numpy(float)
        fold_map = fold_for_positions(target.homologue_position_id)
        role = target.homologue_position_id.astype(str).map(fold_map).to_numpy(int)
        for fold in range(5):
            heldout = role == fold
            excluded = set(target.loc[heldout, "assay_position"])
            fit = ~source.assay_position.isin(excluded).to_numpy()
            if not heldout.any() or not fit.any():
                raise HiddenStateSelectionError("Empty source or target position fold")
            if set(source.loc[fit, "assay_position"]) & excluded:
                raise HiddenStateSelectionError(
                    "Held-out source position entered fitting"
                )
            hidden_state_index, alpha, records = choose_hidden_state_and_alpha(
                {i: source_features[i][fit] for i in CANDIDATE_HIDDEN_STATE_INDICES},
                scores[fit],
                source.loc[fit, "assay_position"].to_numpy(),
            )
            estimate = fit_esmc(
                source_features[hidden_state_index][fit],
                scores[fit],
                target_features[hidden_state_index][heldout],
                alpha,
            )
            baseline_alpha, _ = alpha_selection(
                source.loc[fit], alphas=RIDGE_PENALTIES
            )
            reference = predict_reference(
                source.loc[fit],
                target.loc[heldout, ["wild_type", "mutant", "assay_position"]],
                baseline_alpha,
            )[REFERENCE]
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
            block["model_id"] = MODEL
            block["selected_hidden_state_index"] = hidden_state_index
            block["model_prediction"] = estimate
            block["reference_model_id"] = REFERENCE
            block["reference_prediction"] = reference
            predictions.append(block)
            chosen.append(
                {
                    "direction": direction,
                    "heldout_fold": fold,
                    "source_assay_id": assay,
                    "selected_hidden_state_index": hidden_state_index,
                    "selected_alpha": alpha,
                    "source_fit_rows": int(fit.sum()),
                    "source_fit_positions": int(
                        source.loc[fit, "assay_position"].nunique()
                    ),
                    "excluded_source_positions": len(excluded),
                }
            )
            for item in records:
                selection.append(
                    {"direction": direction, "heldout_fold": fold, **item}
                )

    frame = pd.concat(predictions, ignore_index=True)
    if (
        len(frame) != 3026
        or frame.duplicated(["direction", "target_observation_id"]).any()
        or any(
            len(part) != 1513 or part.homologue_position_id.nunique() != 81
            for _, part in frame.groupby("direction")
        )
    ):
        raise HiddenStateSelectionError(
            "Expected 1,513 target predictions in each direction"
        )
    summary = summarize_positions(frame, repetitions)
    counts = (
        pd.DataFrame(chosen)
        .groupby(["direction", "selected_hidden_state_index"])
        .size()
        .rename("folds")
        .reset_index()
    )

    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "hidden_state_selection_predictions.csv", index=False)
    pd.DataFrame(selection).to_csv(
        output / "hidden_state_selection_source_cv.csv", index=False
    )
    pd.DataFrame(chosen).to_csv(
        output / "hidden_state_selection_by_fold.csv", index=False
    )
    counts.to_csv(output / "hidden_state_selection_counts.csv", index=False)
    summary.to_csv(output / "hidden_state_selection_comparisons.csv", index=False)
    result = {
        "method": "source_position_heldout_five_fold_cv_with_hidden_state_selection",
        "model_id": MODEL,
        "reference_model_id": REFERENCE,
        "hidden_state_candidates": list(CANDIDATE_HIDDEN_STATE_INDICES),
        "penalty_candidates": list(RIDGE_PENALTIES),
        "selected_hidden_state_index_by_fold": {
            f"{row['direction']}|fold_{row['heldout_fold']}": row[
                "selected_hidden_state_index"
            ]
            for row in chosen
        },
        "prediction_count": len(frame),
        "source_only_parameter_selection": True,
        "target_effects_used_for_fitting": False,
        "source_position_bootstrap_repetitions": repetitions,
        "input_sha256": hashes,
    }
    (output / "hidden_state_selection_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result
