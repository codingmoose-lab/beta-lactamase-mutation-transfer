"""Check the marginal-score arithmetic and the ROC AUC, without the model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from betalactamase_transfer.sequence_plm_marginal_scores import (
    AMINO_ACIDS,
    MarginalScoreError,
    roc_auc,
    substitution_scores,
)


def test_roc_auc_matches_a_hand_worked_case() -> None:
    labels = np.array([True, True, False, False])
    assert roc_auc(labels, np.array([4.0, 3.0, 2.0, 1.0])) == pytest.approx(1.0)
    assert roc_auc(labels, np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(0.0)
    assert roc_auc(labels, np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(0.5)
    with pytest.raises(MarginalScoreError):
        roc_auc(np.array([True, True]), np.array([1.0, 2.0]))


def test_scores_are_the_difference_of_two_log_probabilities() -> None:
    order = {residue: index for index, residue in enumerate(AMINO_ACIDS)}
    table = np.zeros((3, 20))
    table[1, order["A"]] = -1.0
    table[1, order["C"]] = -4.0
    tables = {"NDM-1": table}
    sequences = {"NDM-1": "MAG"}
    frame = pd.DataFrame(
        {
            "protein_id": ["NDM-1"],
            "assay_position": [2],
            "wild_type": ["A"],
            "mutant": ["C"],
        }
    )
    assert substitution_scores(frame, tables, sequences)[0] == pytest.approx(-3.0)


def test_a_residue_that_disagrees_with_the_sequence_is_rejected() -> None:
    tables = {"NDM-1": np.zeros((3, 20))}
    sequences = {"NDM-1": "MAG"}
    frame = pd.DataFrame(
        {
            "protein_id": ["NDM-1"],
            "assay_position": [2],
            "wild_type": ["K"],
            "mutant": ["C"],
        }
    )
    with pytest.raises(MarginalScoreError):
        substitution_scores(frame, tables, sequences)


def test_a_position_outside_the_sequence_is_rejected() -> None:
    tables = {"NDM-1": np.zeros((3, 20))}
    sequences = {"NDM-1": "MAG"}
    frame = pd.DataFrame(
        {
            "protein_id": ["NDM-1"],
            "assay_position": [9],
            "wild_type": ["A"],
            "mutant": ["C"],
        }
    )
    with pytest.raises(MarginalScoreError):
        substitution_scores(frame, tables, sequences)
