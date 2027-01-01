"""Check that the hidden-state index is chosen inside the source folds."""

from __future__ import annotations

import numpy as np
import pytest

from betalactamase_transfer.source_position_hidden_state_selection import (
    CANDIDATE_HIDDEN_STATE_INDICES,
    HiddenStateSelectionError,
    choose_hidden_state_and_alpha,
)


def _positions(n: int) -> np.ndarray:
    return np.repeat(np.arange(n // 3), 3)[:n]


def test_candidate_set_is_the_four_recorded_indices() -> None:
    assert CANDIDATE_HIDDEN_STATE_INDICES == (9, 18, 27, 36)


def test_the_informative_hidden_state_is_selected() -> None:
    rng = np.random.default_rng(3)
    n = 90
    positions = _positions(n)
    signal = rng.normal(size=(n, 4))
    scores = 2.0 * signal[:, 0] - 1.0 * signal[:, 1]
    features = {
        9: rng.normal(size=(n, 4)),
        18: rng.normal(size=(n, 4)),
        27: rng.normal(size=(n, 4)),
        36: signal,
    }
    index, alpha, records = choose_hidden_state_and_alpha(
        features, scores, positions, alphas=(0.1, 1.0, 10.0)
    )
    assert index == 36
    assert alpha in (0.1, 1.0, 10.0)
    assert len(records) == 4 * 3
    assert {r["hidden_state_index"] for r in records} == {9, 18, 27, 36}


def test_selection_is_not_fixed_to_the_final_layer() -> None:
    rng = np.random.default_rng(4)
    n = 90
    positions = _positions(n)
    signal = rng.normal(size=(n, 4))
    scores = 1.5 * signal[:, 2]
    features = {i: rng.normal(size=(n, 4)) for i in (18, 27, 36)}
    features[9] = signal
    index, _, _ = choose_hidden_state_and_alpha(
        features, scores, positions, alphas=(0.1, 1.0)
    )
    assert index == 9


def test_missing_candidate_and_length_mismatch_are_rejected() -> None:
    rng = np.random.default_rng(6)
    n = 90
    positions = _positions(n)
    scores = rng.normal(size=n)
    good = {i: rng.normal(size=(n, 3)) for i in (9, 18, 27, 36)}
    with pytest.raises(HiddenStateSelectionError):
        choose_hidden_state_and_alpha(
            {9: good[9]}, scores, positions, hidden_state_indices=(9, 18)
        )
    bad = dict(good)
    bad[27] = rng.normal(size=(n - 3, 3))
    with pytest.raises(HiddenStateSelectionError):
        choose_hidden_state_and_alpha(bad, scores, positions)
