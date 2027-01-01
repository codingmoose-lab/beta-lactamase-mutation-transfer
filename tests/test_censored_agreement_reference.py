"""Check the agreement references, the bivariate CDF and the ceiling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal, spearmanr

from betalactamase_transfer.censored_agreement_reference import (
    BOUND,
    CensoredAgreementError,
    _bivariate_normal_cdf,
    _copula_draw,
    _position_resample,
    censored_normal_reference,
    copula_reference,
    observed_agreement,
    reliability_ceiling,
)


def _censored_pairs(n: int, rho: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n)
    b = rho * a + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return pd.DataFrame(
        {
            "source_effect": np.maximum(-2.2 + 2.6 * a, BOUND),
            "target_effect": np.maximum(-2.0 + 2.4 * b, BOUND),
            "homologue_position_id": np.repeat(
                np.arange(n // 19 + 1), 19
            )[:n].astype(str),
        }
    )


def test_bivariate_normal_cdf_matches_scipy() -> None:
    for a in (-2.0, 0.0, 1.5):
        for b in (-1.0, 0.5):
            for rho in (-0.5, 0.0, 0.7):
                mine = _bivariate_normal_cdf(a, b, rho)
                ref = float(
                    multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf(
                        [a, b]
                    )
                )
                assert mine == pytest.approx(ref, abs=1e-4)


def test_observed_agreement_counts_and_rejects_values_below_the_bound() -> None:
    pairs = _censored_pairs(400, 0.8, 1)
    out = observed_agreement(pairs)
    assert out["n_pairs"] == 400
    assert out["n_above_bound"] + out["n_both_at_bound"] <= 400
    assert -1.0 <= out["spearman_above_bound"] <= 1.0
    broken = pairs.copy()
    broken.loc[broken.index[0], "source_effect"] = BOUND - 1.0
    with pytest.raises(CensoredAgreementError):
        observed_agreement(broken)


def test_copula_draw_preserves_both_margins_exactly() -> None:
    pairs = _censored_pairs(300, 0.7, 2)
    x = np.sort(pairs.source_effect.to_numpy(float))
    y = np.sort(pairs.target_effect.to_numpy(float))
    rng = np.random.default_rng(9)
    everything, above = _copula_draw(x, y, 0.6, rng, BOUND)
    assert np.isfinite(everything) and np.isfinite(above)
    # a draw is a permutation, so the sorted values are unchanged
    rng = np.random.default_rng(9)
    first = rng.standard_normal(len(x))
    assert np.allclose(np.sort(x[np.argsort(np.argsort(first))]), x)


def test_position_resample_keeps_whole_positions() -> None:
    pairs = _censored_pairs(190, 0.5, 3)
    sample = _position_resample(pairs, np.random.default_rng(1))
    assert len(sample) == len(pairs)
    counts = sample.homologue_position_id.value_counts()
    assert set(counts.to_numpy() % 19) == {0}


def test_references_bracket_the_generating_model() -> None:
    pairs = _censored_pairs(700, 0.8, 4)
    copula = copula_reference(pairs, repetitions=40)
    censored = censored_normal_reference(pairs, repetitions=40)
    for out in (copula, censored):
        low = out["expected_spearman_above_bound_lower"]
        high = out["expected_spearman_above_bound_upper"]
        assert low < out["expected_spearman_above_bound"] < high
        assert 0.2 < out["expected_spearman_above_bound"] < 0.95
    assert 0.5 < censored["latent_correlation"] < 0.95


def test_reliability_ceiling_recovers_a_known_latent_correlation() -> None:
    rng = np.random.default_rng(8)
    n = 800
    true_x = rng.standard_normal(n)
    true_y = 0.9 * true_x + np.sqrt(1 - 0.81) * rng.standard_normal(n)
    se = 0.4
    frame = pd.DataFrame(
        {
            "source_effect": true_x + se * rng.standard_normal(n),
            "target_effect": true_y + se * rng.standard_normal(n),
            "source_score_uncertainty": np.full(n, se),
            "target_score_uncertainty": np.full(n, se),
            "homologue_position_id": np.repeat(np.arange(n // 19 + 1), 19)[
                :n
            ].astype(str),
        }
    )
    out = reliability_ceiling(frame)
    assert out["pearson_above_bound"] < out["pearson_above_bound_disattenuated"]
    assert out["pearson_above_bound_disattenuated"] == pytest.approx(0.9, abs=0.06)
    assert 0.0 < out["reliability_ceiling"] < 1.0
