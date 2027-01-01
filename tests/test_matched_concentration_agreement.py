"""Check assay-aware condition selection, pairing and the agreement values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from betalactamase_transfer.matched_concentration_agreement import (
    MatchedConcentrationError,
    agreement,
    condition_rows,
    pair_substitutions,
    published_conditions,
)

# VIM-2 at 128 exists in two series, as it does in the study's own tables.
SETTINGS = (
    ("NDM-1", "ndm1_2024_dms", 10, 256.0),
    ("VIM-2", "vim2_2020_dms", 40, 128.0),
    ("VIM-2", "vim2_2022_dms", 40, 128.0),
    ("VIM-2", "vim2_2022_dms", 40, 256.0),
)


def _observations() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    rows = []
    for protein, assay, offset, concentration in SETTINGS:
        for step in range(40):
            score = float(rng.normal(-1.5, 2.0))
            rows.append(
                {
                    "observation_id": f"{assay}-{concentration:g}-{step}",
                    "assay_id": assay,
                    "protein_id": protein,
                    "assay_position": offset + step // 4,
                    "wild_type": "A",
                    "mutant": "ACDEFGHIKL"[step % 10],
                    "score_original": score,
                    "score_analysis": max(score, -4.0),
                    "antibiotic": "AMP",
                    "concentration": concentration,
                    "temperature_c": 37.0,
                }
            )
    return pd.DataFrame(rows)


def _correspondence() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ndm_assay_position": list(range(10, 20)),
            "vim_assay_position": list(range(40, 50)),
            "same_wild_type_residue": [True] * 10,
        }
    )


def _paired(observations: pd.DataFrame) -> pd.DataFrame:
    ndm = observations.loc[observations.assay_id.eq("ndm1_2024_dms")]
    vim = observations.loc[
        observations.assay_id.eq("vim2_2020_dms")
        & np.isclose(observations.concentration, 128.0)
    ]
    return pd.DataFrame(
        {
            "direction": ["NDM-1_to_VIM-2"] * len(ndm),
            "source_observation_id": ndm.observation_id.to_numpy(),
            "target_observation_id": vim.observation_id.to_numpy(),
        }
    )


def test_one_concentration_in_two_series_needs_the_assay() -> None:
    observations = _observations()
    # Both series hold VIM-2 at 128, so the assay identifier decides.
    both = observations.loc[
        observations.protein_id.eq("VIM-2")
        & np.isclose(observations.concentration, 128.0)
    ]
    assert both.assay_id.nunique() == 2
    rows = condition_rows(observations, "VIM-2", 128.0, "vim2_2020_dms")
    assert len(rows) == 40 and set(rows.assay_id) == {"vim2_2020_dms"}
    other = condition_rows(observations, "VIM-2", 128.0, "vim2_2022_dms")
    assert set(other.assay_id) == {"vim2_2022_dms"}
    assert not set(rows.observation_id) & set(other.observation_id)


def test_absent_assay_or_concentration_is_rejected() -> None:
    observations = _observations()
    with pytest.raises(MatchedConcentrationError):
        condition_rows(observations, "VIM-2", 999.0, "vim2_2022_dms")
    with pytest.raises(MatchedConcentrationError):
        condition_rows(observations, "VIM-2", 128.0, "no_such_assay")


def test_repeated_records_inside_one_assay_are_rejected() -> None:
    observations = _observations()
    doubled = pd.concat(
        [observations, observations.loc[observations.assay_id.eq("vim2_2022_dms")]],
        ignore_index=True,
    )
    with pytest.raises(MatchedConcentrationError):
        condition_rows(doubled, "VIM-2", 256.0, "vim2_2022_dms")


def test_published_conditions_are_read_from_the_paired_table() -> None:
    observations = _observations()
    found = published_conditions(observations, _paired(observations))
    assert found["ndm"]["assay_id"] == "ndm1_2024_dms"
    assert float(found["ndm"]["concentration"]) == 256.0
    assert found["vim"]["assay_id"] == "vim2_2020_dms"
    assert float(found["vim"]["concentration"]) == 128.0


def test_pairing_uses_positions_that_share_a_wild_type_residue() -> None:
    observations = _observations()
    ndm = condition_rows(observations, "NDM-1", 256.0, "ndm1_2024_dms")
    vim = condition_rows(observations, "VIM-2", 256.0, "vim2_2022_dms")
    paired = pair_substitutions(_correspondence(), ndm, vim)
    assert not paired.empty and (paired.wild_type == "A").all()
    assert set(paired.columns) >= {
        "score_analysis_ndm",
        "score_analysis_vim",
        "score_original_ndm",
        "score_original_vim",
    }


def test_agreement_reports_three_correlations_and_the_bound_counts() -> None:
    observations = _observations()
    ndm = condition_rows(observations, "NDM-1", 256.0, "ndm1_2024_dms")
    vim = condition_rows(observations, "VIM-2", 256.0, "vim2_2022_dms")
    out = agreement(pair_substitutions(_correspondence(), ndm, vim))
    for key in (
        "spearman_original",
        "spearman_bounded",
        "spearman_above_minimum",
        "n_above_minimum_both",
        "n_at_minimum_both",
    ):
        assert key in out
    assert -1.0 <= out["spearman_bounded"] <= 1.0


def test_agreement_rejects_a_population_with_too_few_above_the_bound() -> None:
    frame = pd.DataFrame(
        {
            "ndm_assay_position": [1, 1, 2],
            "score_original_ndm": [-9.0, -9.0, -9.0],
            "score_original_vim": [-9.0, -9.0, -9.0],
            "score_analysis_ndm": [-4.0, -4.0, -4.0],
            "score_analysis_vim": [-4.0, -4.0, -4.0],
        }
    )
    with pytest.raises(MatchedConcentrationError):
        agreement(frame)
