"""Check distance banding and the per-band comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from betalactamase_transfer.catalytic_distance_comparison import (
    BAND_NAMES,
    DISTANCE,
    CatalyticDistanceError,
    assign_bands,
    band_metrics,
    paired_band_differences,
)


def _frame(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(12)
    distance = np.concatenate(
        [
            rng.uniform(2, 7.5, n // 3),
            rng.uniform(9, 19, n // 3),
            rng.uniform(21, 35, n - 2 * (n // 3)),
        ]
    )
    truth = rng.normal(size=len(distance))
    rows = []
    for index, (d, y) in enumerate(zip(distance, truth)):
        # structure helps far from the site, sequence helps near it
        sequence_error = 0.2 + 0.03 * d
        structure_error = 1.2 - 0.03 * d
        rows.append(
            {
                "observation_id": f"o{index}",
                "evaluation_group": "test",
                "assay_position": index // 3,
                "score_analysis": y,
                DISTANCE: d,
                "model_id": "esmc_site_delta_ridge",
                "prediction": y + sequence_error,
            }
        )
        rows.append(
            {
                "observation_id": f"o{index}",
                "evaluation_group": "test",
                "assay_position": index // 3,
                "score_analysis": y,
                DISTANCE: d,
                "model_id": "residue_structural_descriptor_ridge",
                "prediction": y + structure_error,
            }
        )
    return pd.DataFrame(rows)


def test_bands_cover_the_three_ranges() -> None:
    banded = assign_bands(_frame())
    assert set(banded.distance_band) == set(BAND_NAMES)
    near = banded.loc[banded.distance_band.eq("within_8_angstrom")]
    assert near[DISTANCE].max() < 8.0


def test_rows_without_a_finite_distance_are_rejected() -> None:
    frame = _frame()
    frame[DISTANCE] = np.nan
    with pytest.raises(CatalyticDistanceError):
        assign_bands(frame)


def test_band_metrics_report_each_model_in_each_band() -> None:
    metrics = band_metrics(assign_bands(_frame()))
    assert set(metrics.distance_band) == set(BAND_NAMES)
    assert set(metrics.model_id) == {
        "esmc_site_delta_ridge",
        "residue_structural_descriptor_ridge",
    }
    assert (metrics.n_observations >= 30).all()


def test_the_paired_difference_changes_sign_with_distance() -> None:
    out = paired_band_differences(
        assign_bands(_frame()),
        "esmc_site_delta_ridge",
        "residue_structural_descriptor_ridge",
        200,
    )
    near = out.loc[out.distance_band.eq("within_8_angstrom")].iloc[0]
    far = out.loc[out.distance_band.eq("beyond_20_angstrom")].iloc[0]
    # positive means the sequence model has the smaller error
    assert near.mae_sequence_minus_structure > 0
    assert far.mae_sequence_minus_structure < 0
    assert near.mae_difference_ci_lower <= near.mae_sequence_minus_structure
    assert far.mae_sequence_minus_structure <= far.mae_difference_ci_upper
