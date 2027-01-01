"""Sequence against structural inputs in bands of distance to the catalytic zinc.

The study compares sequence and structural inputs over whole proteins and finds
no consistent gain from structure. A protein-wide average can hide a gain that
exists only at a distance from the active site: Dhakal and colleagues report
such a pattern for TEM-1. Every position already carries a C-alpha distance to
the catalytic zinc centroid, so this module repeats the comparison inside
distance bands, on predictions the study has already saved.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .source_full_position_baselines import SOURCE, digest

PREDICTIONS = (
    "data/interim/structure_matched_model_comparison/structure_matched_predictions.csv"
)
FEATURES = "data/processed/residue_features.csv"
DISTANCE = "ca_distance_to_catalytic_zinc_centroid_angstrom"
BAND_EDGES = (0.0, 8.0, 20.0, float("inf"))
BAND_NAMES = ("within_8_angstrom", "8_to_20_angstrom", "beyond_20_angstrom")
MEASURED_COLUMNS = ("y_true", "score_analysis", "measured_effect", "target_effect")
PREDICTION_COLUMNS = (
    "y_pred",
    "prediction",
    "model_prediction",
    "predicted_score",
    "predicted_effect",
    "prediction_value",
    "fitted_value",
    "predicted_value",
    "score_prediction",
    "y_pred",
)


class CatalyticDistanceError(ValueError):
    """A prediction table, distance column or band-population check failed."""


def load_inputs(
    root: Path, prediction_column: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read the saved predictions and the residue features they join to.

    The saved prediction table already carries the measured value and the
    fitted value for each row, so no measurement file is read here.
    """
    paths = {"predictions": root / PREDICTIONS, "features": root / FEATURES}
    for name, path in paths.items():
        if not path.is_file():
            raise CatalyticDistanceError(f"Required table absent ({name}): {path}")
    predictions = pd.read_csv(
        paths["predictions"], dtype={"observation_id": str}, low_memory=False
    )
    for needed in ("observation_id", "model_id", "protein_id", "assay_position"):
        if needed not in predictions.columns:
            raise CatalyticDistanceError(
                f"Prediction table lacks column: {needed}. Columns present: "
                f"{sorted(predictions.columns)}"
            )

    def resolve(named, candidates, role):
        if named:
            if named not in predictions.columns:
                raise CatalyticDistanceError(
                    f"Named {role} column absent: {named}. Columns present: "
                    f"{sorted(predictions.columns)}"
                )
            return named
        found = next((c for c in candidates if c in predictions.columns), None)
        if found is None:
            numeric = [
                c for c in predictions.columns
                if pd.api.types.is_numeric_dtype(predictions[c])
                and c not in ("assay_position", "concentration", "temperature_c",
                              "evaluation_iteration", "selected_radius",
                              "selected_hidden_state_index", "selected_alpha")
            ]
            raise CatalyticDistanceError(
                f"No {role} column found. Tried {list(candidates)}. Columns "
                f"present: {sorted(predictions.columns)}. Numeric candidates: "
                f"{numeric}."
            )
        return found

    prediction_name = resolve(prediction_column, PREDICTION_COLUMNS, "prediction")
    measured_name = resolve(None, MEASURED_COLUMNS, "measured")
    predictions = predictions.rename(
        columns={prediction_name: "prediction", measured_name: "score_analysis"}
    )

    features = pd.read_csv(paths["features"], low_memory=False)
    for needed in ("protein_id", "assay_position", DISTANCE):
        if needed not in features.columns:
            raise CatalyticDistanceError(f"Residue features lack column: {needed}")
    hashes = {
        PREDICTIONS: digest(paths["predictions"]),
        FEATURES: digest(paths["features"]),
    }
    return predictions, features, hashes


def assign_bands(frame: pd.DataFrame) -> pd.DataFrame:
    """Label each row by its C-alpha distance to the catalytic zinc centroid."""
    distance = frame[DISTANCE].to_numpy(float)
    if not np.isfinite(distance).any():
        raise CatalyticDistanceError("No finite catalytic-zinc distances")
    labels = np.full(len(frame), "", dtype=object)
    for index, name in enumerate(BAND_NAMES):
        low, high = BAND_EDGES[index], BAND_EDGES[index + 1]
        labels[(distance >= low) & (distance < high)] = name
    out = frame.copy()
    out["distance_band"] = labels
    out = out.loc[out.distance_band.ne("")]
    if out.empty:
        raise CatalyticDistanceError("No rows fell inside a distance band")
    return out


def band_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Error and rank agreement for each model inside each band."""
    rows = []
    for (evaluation, band, model), part in frame.groupby(
        ["evaluation_group", "distance_band", "model_id"], sort=True
    ):
        if len(part) < 30:
            continue
        y = part.score_analysis.to_numpy(float)
        estimate = part.prediction.to_numpy(float)
        rows.append(
            {
                "evaluation_group": evaluation,
                "distance_band": band,
                "model_id": model,
                "n_observations": len(part),
                "n_positions": int(part.assay_position.nunique()),
                "median_distance_angstrom": float(part[DISTANCE].median()),
                "mae": float(np.abs(y - estimate).mean()),
                "spearman": float(spearmanr(y, estimate).statistic),
            }
        )
    if not rows:
        raise CatalyticDistanceError("No band held at least 30 observations")
    return pd.DataFrame(rows)


def paired_band_differences(
    frame: pd.DataFrame, sequence_model: str, structure_model: str, repetitions: int
) -> pd.DataFrame:
    """Paired error difference inside each band, resampled over positions."""
    rows = []
    for (evaluation, band), part in frame.groupby(
        ["evaluation_group", "distance_band"], sort=True
    ):
        wide = part.pivot_table(
            index=["observation_id", "assay_position", "score_analysis"],
            columns="model_id",
            values="prediction",
            aggfunc="first",
        ).reset_index()
        if sequence_model not in wide.columns or structure_model not in wide.columns:
            continue
        wide = wide.dropna(subset=[sequence_model, structure_model])
        if len(wide) < 30:
            continue
        y = wide.score_analysis.to_numpy(float)
        gain = np.abs(y - wide[structure_model].to_numpy(float)) - np.abs(
            y - wide[sequence_model].to_numpy(float)
        )
        groups = wide.assay_position.astype(str).to_numpy()
        index = [np.flatnonzero(groups == p) for p in sorted(set(groups))]
        rng = np.random.default_rng(
            int(
                hashlib.sha256(f"{evaluation}|{band}|distance".encode()).hexdigest()[
                    :8
                ],
                16,
            )
        )
        values = []
        for _ in range(repetitions):
            picked = np.concatenate(
                [index[j] for j in rng.integers(len(index), size=len(index))]
            )
            values.append(float(gain[picked].mean()))
        low, high = (float(v) for v in np.quantile(values, [0.025, 0.975]))
        rows.append(
            {
                "evaluation_group": evaluation,
                "distance_band": band,
                "sequence_model_id": sequence_model,
                "structure_model_id": structure_model,
                "n_observations": len(wide),
                "n_positions": len(index),
                "mae_sequence_minus_structure": float(gain.mean()),
                "mae_difference_ci_lower": low,
                "mae_difference_ci_upper": high,
                "bootstrap_repetitions": repetitions,
            }
        )
    return pd.DataFrame(rows)


def run(
    root: Path,
    output: Path,
    sequence_model: str = "structure_matched_esmc_site_delta_ridge",
    structure_model: str = "experimental_structure_descriptor_ridge",
    repetitions: int = 10000,
    prediction_column: str | None = None,
) -> dict:
    """Repeat the sequence-against-structure comparison inside distance bands."""
    predictions, features, hashes = load_inputs(root, prediction_column)
    if "evaluation_group" not in predictions.columns:
        for candidate in ("scheme_id", "evaluation_group_id", "task_id"):
            if candidate in predictions.columns:
                predictions = predictions.assign(
                    evaluation_group=predictions[candidate].astype(str)
                )
                break
        else:
            predictions = predictions.assign(evaluation_group="all")
    if "evaluation_role" in predictions.columns:
        predictions = predictions.assign(
            evaluation_group=predictions.evaluation_group.astype(str)
            + "|"
            + predictions.evaluation_role.astype(str)
        )
    joined = predictions.merge(
        features[["protein_id", "assay_position", DISTANCE]],
        on=["protein_id", "assay_position"],
        how="left",
        validate="many_to_one",
    )
    if joined.empty:
        raise CatalyticDistanceError("No predictions carried a residue distance")
    banded = assign_bands(joined)
    metrics = band_metrics(banded)
    available = sorted(set(banded.model_id))
    differences = paired_band_differences(
        banded, sequence_model, structure_model, repetitions
    )

    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "catalytic_distance_band_metrics.csv", index=False)
    differences.to_csv(
        output / "catalytic_distance_band_comparisons.csv", index=False
    )
    result = {
        "band_edges_angstrom": [
            edge if np.isfinite(edge) else None for edge in BAND_EDGES
        ],
        "band_names": list(BAND_NAMES),
        "distance_column": DISTANCE,
        "models_present": available,
        "sequence_model_id": sequence_model,
        "structure_model_id": structure_model,
        "paired_comparisons_written": int(len(differences)),
        "bootstrap_repetitions": repetitions,
        "note": (
            "Bands follow the thresholds used by Dhakal and colleagues so the "
            "two studies can be read side by side. If the paired table is empty, "
            "pass --sequence-model and --structure-model from models_present."
        ),
        "input_sha256": hashes,
    }
    (output / "catalytic_distance_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result
