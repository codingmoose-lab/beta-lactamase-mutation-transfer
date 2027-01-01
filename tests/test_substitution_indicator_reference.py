"""Check substitution-pair encoding, Ridge fitting and penalty selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from betalactamase_transfer.substitution_indicator_reference import (
    ORDERED_PAIRS,
    SubstitutionIndicatorError,
    paired_interval,
    substitution_alpha_selection,
    substitution_matrix,
    substitution_ridge_fit,
)


def test_matrix_has_one_column_for_each_ordered_pair() -> None:
    frame = pd.DataFrame({"wild_type": ["A", "C"], "mutant": ["C", "A"]})
    x = substitution_matrix(frame)
    assert x.shape == (2, 1 + len(ORDERED_PAIRS)) and len(ORDERED_PAIRS) == 380
    assert (x[:, 0] == 1.0).all()
    assert x[0].sum() == 2.0 and x[1].sum() == 2.0
    assert not np.array_equal(x[0], x[1])


def test_matrix_rejects_unknown_residue() -> None:
    with pytest.raises(SubstitutionIndicatorError):
        substitution_matrix(pd.DataFrame({"wild_type": ["A"], "mutant": ["X"]}))


def test_interaction_is_representable_unlike_the_additive_model() -> None:
    # A->C and D->E share no amino acid, so an additive model separates them,
    # but A->C and A->E differ only in the pair, which the additive model cannot
    # tell apart from D->C against D->E. The indicator model can.
    frame = pd.DataFrame({"wild_type": list("AADD"), "mutant": list("CECE")})
    x = substitution_matrix(frame)
    assert np.linalg.matrix_rank(x) == 4


def test_ridge_fit_and_penalty_selection_run_on_grouped_positions() -> None:
    rng = np.random.default_rng(5)
    pairs = [("A", "C"), ("A", "E"), ("D", "C"), ("D", "E"), ("K", "R")]
    rows = []
    for position in range(24):
        for wild, mutant in pairs:
            rows.append(
                {
                    "assay_position": position,
                    "wild_type": wild,
                    "mutant": mutant,
                    "score_analysis": float(
                        {"AC": 1.0, "AE": -2.0, "DC": 0.5, "DE": -1.0, "KR": 2.0}[
                            wild + mutant
                        ]
                        + rng.normal(0, 0.05)
                    ),
                }
            )
    train = pd.DataFrame(rows)
    alpha, records = substitution_alpha_selection(train, alphas=(0.1, 1.0, 100.0))
    assert alpha in (0.1, 1.0, 100.0) and len(records) == 3
    beta = substitution_ridge_fit(train, alpha)
    assert np.isfinite(beta).all() and len(beta) == 1 + len(ORDERED_PAIRS)
    estimate = substitution_matrix(train) @ beta
    assert float(np.abs(estimate - train.score_analysis).mean()) < 0.4


def test_ridge_rejects_a_non_positive_penalty() -> None:
    frame = pd.DataFrame(
        {"wild_type": ["A"], "mutant": ["C"], "score_analysis": [1.0]}
    )
    with pytest.raises(SubstitutionIndicatorError):
        substitution_ridge_fit(frame, 0.0)


def test_paired_interval_brackets_a_known_gain() -> None:
    n = 200
    frame = pd.DataFrame(
        {
            "target_effect": np.zeros(n),
            "better": np.full(n, 0.1),
            "worse": np.full(n, 0.6),
            "homologue_position_id": np.repeat(np.arange(20), 10).astype(str),
        }
    )
    out = paired_interval(frame, "better", "worse", 200, "test")
    assert out["mae_difference"] == pytest.approx(0.5, abs=1e-9)
    assert out["mae_difference_ci_lower"] <= 0.5 <= out["mae_difference_ci_upper"]
