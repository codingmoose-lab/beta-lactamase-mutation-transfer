"""Reference values for the above-minimum agreement between NDM-1 and VIM-2.

Agreement between equivalent substitutions falls from 0.663 across all paired
measurements to 0.310 among the pairs above the common lower bound in both
enzymes. Part of that fall follows from the bound itself and from keeping only
pairs that clear it in both enzymes, which removes ties and narrows the range.
This module says how large that part is, in three ways that make different
assumptions, and how large a correlation the replicate spread in the two assays
permits.

Reference one keeps each enzyme's measured distribution exactly, including the
mass at the bound, and couples the two with a single Gaussian copula whose
correlation is set so that the simulated all-pairs Spearman matches the
measured one. Any dependence above that single parameter is removed, so the
above-bound correlation it produces is what the bound and the double selection
alone would give.

Reference two fits a bivariate normal censored at the bound by maximum
likelihood and reads the above-bound correlation off simulations from the fit.

The reliability ceiling disattenuates the measured correlation using the
reported replicate standard errors, and is the largest correlation the two
assays could show if the substitutions agreed perfectly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import norm, spearmanr

from .source_full_position_baselines import (
    MATCHED,
    SOURCE,
    DIRECTIONS,
    digest,
)

BOUND = -4.0
PRIMARY_DIRECTION = "NDM-1_to_VIM-2"
DRAWS = 10000


class CensoredAgreementError(ValueError):
    """A paired population, bound or replicate-spread check failed."""


def load_pairs(root: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read the 1,513 paired substitutions with their replicate standard errors."""
    paired_file = root / MATCHED
    source_file = root / SOURCE
    for path in (paired_file, source_file):
        if not path.is_file():
            raise CensoredAgreementError(f"Required table absent: {path}")
    pairs = pd.read_csv(
        paired_file,
        dtype={"source_observation_id": str, "target_observation_id": str},
        low_memory=False,
    )
    if set(pairs.direction) != set(DIRECTIONS):
        raise CensoredAgreementError("Paired table does not hold both directions")
    rows = pairs.loc[pairs.direction.eq(PRIMARY_DIRECTION)].copy()
    if len(rows) != 1513 or rows.homologue_position_id.nunique() != 81:
        raise CensoredAgreementError("Expected 1,513 pairs at 81 positions")
    spread = pd.read_csv(
        source_file,
        usecols=["observation_id", "score_uncertainty", "biological_replicates"],
        dtype={"observation_id": str},
        low_memory=False,
    )
    for side in ("source", "target"):
        rows = rows.merge(
            spread.rename(
                columns={
                    "observation_id": f"{side}_observation_id",
                    "score_uncertainty": f"{side}_score_uncertainty",
                    "biological_replicates": f"{side}_biological_replicates",
                }
            ),
            on=f"{side}_observation_id",
            how="left",
            validate="one_to_one",
        )
    hashes = {MATCHED: digest(paired_file), SOURCE: digest(source_file)}
    return rows, hashes


def observed_agreement(pairs: pd.DataFrame, bound: float = BOUND) -> dict:
    """Spearman across all pairs and among pairs above the bound in both."""
    x = pairs.source_effect.to_numpy(float)
    y = pairs.target_effect.to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise CensoredAgreementError("Non-finite paired effects")
    if x.min() < bound - 1e-9 or y.min() < bound - 1e-9:
        raise CensoredAgreementError("Paired effects fall below the stated bound")
    above = (x > bound + 1e-9) & (y > bound + 1e-9)
    if above.sum() < 30:
        raise CensoredAgreementError("Too few above-bound pairs")
    return {
        "n_pairs": int(len(x)),
        "n_above_bound": int(above.sum()),
        "n_both_at_bound": int(((~(x > bound + 1e-9)) & (~(y > bound + 1e-9))).sum()),
        "spearman_all_pairs": float(spearmanr(x, y).statistic),
        "spearman_above_bound": float(spearmanr(x[above], y[above]).statistic),
    }


def _copula_draw(
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
    latent: float,
    rng: np.random.Generator,
    bound: float,
) -> tuple[float, float]:
    """Couple the two measured margins with one Gaussian dependence term.

    Each draw is a permutation of the measured values, so both marginal
    distributions, and the number of values sitting at the bound, are exactly
    those of the data. Only the pairing changes.
    """
    n = len(x_sorted)
    first = rng.standard_normal(n)
    second = latent * first + np.sqrt(max(0.0, 1.0 - latent * latent)) * (
        rng.standard_normal(n)
    )
    xs = x_sorted[np.argsort(np.argsort(first))]
    ys = y_sorted[np.argsort(np.argsort(second))]
    all_pairs = float(spearmanr(xs, ys).statistic)
    above = (xs > bound + 1e-9) & (ys > bound + 1e-9)
    if above.sum() < 30:
        return all_pairs, float("nan")
    return all_pairs, float(spearmanr(xs[above], ys[above]).statistic)


def _calibrate_latent(
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
    target: float,
    bound: float,
    seed: int,
    inner: int = 8,
) -> float:
    """Find the dependence term whose draws match the measured all-pairs rho."""

    def gap(latent: float) -> float:
        rng = np.random.default_rng(seed)
        values = [
            _copula_draw(x_sorted, y_sorted, latent, rng, bound)[0]
            for _ in range(inner)
        ]
        return float(np.mean(values)) - target

    try:
        return float(brentq(gap, 0.01, 0.999, xtol=5e-4, maxiter=60))
    except ValueError as exc:
        raise CensoredAgreementError(
            "Could not match the measured all-pairs Spearman with one copula term"
        ) from exc


def _position_resample(
    pairs: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Resample whole homologous positions, as the study's other intervals do."""
    groups = pairs.homologue_position_id.astype(str).to_numpy()
    index = [np.flatnonzero(groups == p) for p in sorted(set(groups))]
    picked = np.concatenate(
        [index[j] for j in rng.integers(len(index), size=len(index))]
    )
    return pairs.iloc[picked]


def copula_reference(
    pairs: pd.DataFrame,
    bound: float = BOUND,
    repetitions: int = 200,
    seed: int = 20270101,
) -> dict:
    """Above-bound Spearman with the measured margins and one dependence term.

    The interval resamples whole homologous positions and repeats the whole
    procedure, calibration included, so it carries the uncertainty in the
    dependence term and not only simulation noise.
    """
    x = pairs.source_effect.to_numpy(float)
    y = pairs.target_effect.to_numpy(float)
    latent = _calibrate_latent(
        np.sort(x), np.sort(y), float(spearmanr(x, y).statistic), bound, seed
    )
    rng = np.random.default_rng(seed)
    point = [
        _copula_draw(np.sort(x), np.sort(y), latent, rng, bound)[1]
        for _ in range(max(40, repetitions // 4))
    ]
    point = [v for v in point if np.isfinite(v)]

    values, latents = [], []
    for step in range(repetitions):
        sample = _position_resample(pairs, rng)
        sx = sample.source_effect.to_numpy(float)
        sy = sample.target_effect.to_numpy(float)
        try:
            lat = _calibrate_latent(
                np.sort(sx), np.sort(sy), float(spearmanr(sx, sy).statistic),
                bound, seed + step + 1,
            )
        except CensoredAgreementError:
            continue
        _, above = _copula_draw(np.sort(sx), np.sort(sy), lat, rng, bound)
        if np.isfinite(above):
            values.append(above)
            latents.append(lat)
    if len(values) < repetitions // 2 or not point:
        raise CensoredAgreementError("Too few usable copula repetitions")
    low, high = (float(v) for v in np.quantile(values, [0.025, 0.975]))
    return {
        "reference": "gaussian_copula_measured_margins",
        "latent_correlation": float(latent),
        "latent_correlation_lower": float(np.quantile(latents, 0.025)),
        "latent_correlation_upper": float(np.quantile(latents, 0.975)),
        "expected_spearman_above_bound": float(np.mean(point)),
        "expected_spearman_above_bound_lower": low,
        "expected_spearman_above_bound_upper": high,
        "repetitions": len(values),
        "interval_basis": "grouped bootstrap over homologous positions",
    }


def _censored_log_likelihood(
    theta: np.ndarray, x: np.ndarray, y: np.ndarray, bound: float
) -> float:
    m1, m2, log_s1, log_s2, z = theta
    s1, s2 = float(np.exp(log_s1)), float(np.exp(log_s2))
    rho = float(np.tanh(z))
    if not np.isfinite([m1, m2, s1, s2, rho]).all() or s1 <= 0 or s2 <= 0:
        return 1e12
    r2 = max(1e-10, 1.0 - rho * rho)
    root = np.sqrt(r2)
    free_x, free_y = x > bound + 1e-9, y > bound + 1e-9
    total = 0.0

    both = free_x & free_y
    if both.any():
        u = (x[both] - m1) / s1
        v = (y[both] - m2) / s2
        quad = (u * u - 2 * rho * u * v + v * v) / r2
        total += float(
            np.sum(-np.log(2 * np.pi * s1 * s2 * root) - 0.5 * quad)
        )
    only_y = (~free_x) & free_y
    if only_y.any():
        v = (y[only_y] - m2) / s2
        conditional = (bound - (m1 + rho * s1 * v)) / (s1 * root)
        total += float(
            np.sum(norm.logpdf(v) - np.log(s2) + norm.logcdf(conditional))
        )
    only_x = free_x & (~free_y)
    if only_x.any():
        u = (x[only_x] - m1) / s1
        conditional = (bound - (m2 + rho * s2 * u)) / (s2 * root)
        total += float(
            np.sum(norm.logpdf(u) - np.log(s1) + norm.logcdf(conditional))
        )
    neither = (~free_x) & (~free_y)
    if neither.any():
        a, b = (bound - m1) / s1, (bound - m2) / s2
        probability = _bivariate_normal_cdf(a, b, rho)
        total += float(neither.sum()) * float(np.log(max(probability, 1e-300)))
    if not np.isfinite(total):
        return 1e12
    return -total


def _bivariate_normal_cdf(a: float, b: float, rho: float, nodes: int = 400) -> float:
    """P(X <= a, Y <= b) for a standard bivariate normal, by numerical integration."""
    if rho <= -0.9999:
        return float(max(0.0, norm.cdf(a) + norm.cdf(b) - 1.0))
    if rho >= 0.9999:
        return float(min(norm.cdf(a), norm.cdf(b)))
    lower = -8.0
    t = np.linspace(lower, a, nodes) if a > lower else np.array([lower])
    if len(t) < 2:
        return float(norm.cdf(a) * norm.cdf(b))
    inner = norm.cdf((b - rho * t) / np.sqrt(1.0 - rho * rho))
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return float(integrate(norm.pdf(t) * inner, t))


def _fit_censored_normal(
    x: np.ndarray, y: np.ndarray, bound: float
) -> tuple[float, float, float, float, float]:
    """Maximum likelihood for a bivariate normal censored at the bound."""
    free = (x > bound + 1e-9) & (y > bound + 1e-9)
    if free.sum() < 30:
        raise CensoredAgreementError("Too few above-bound pairs to fit")
    start = np.array(
        [
            float(x[free].mean()),
            float(y[free].mean()),
            float(np.log(max(x[free].std(), 0.1))),
            float(np.log(max(y[free].std(), 0.1))),
            float(
                np.arctanh(np.clip(np.corrcoef(x[free], y[free])[0, 1], -0.95, 0.95))
            ),
        ]
    )
    fit = minimize(
        _censored_log_likelihood,
        start,
        args=(x, y, bound),
        method="Nelder-Mead",
        options={"maxiter": 40000, "maxfev": 40000, "xatol": 1e-8, "fatol": 1e-8},
    )
    if fit.fun >= 1e11:
        raise CensoredAgreementError("Censored bivariate normal fit did not converge")
    m1, m2, log_s1, log_s2, z = fit.x
    return (
        float(m1),
        float(m2),
        float(np.exp(log_s1)),
        float(np.exp(log_s2)),
        float(np.tanh(z)),
    )


def _simulate_above_bound(
    parameters: tuple[float, float, float, float, float],
    n: int,
    bound: float,
    rng: np.random.Generator,
) -> float:
    m1, m2, s1, s2, rho = parameters
    a = rng.standard_normal(n)
    b = rho * a + np.sqrt(max(0.0, 1.0 - rho * rho)) * rng.standard_normal(n)
    xs = np.maximum(m1 + s1 * a, bound)
    ys = np.maximum(m2 + s2 * b, bound)
    above = (xs > bound + 1e-9) & (ys > bound + 1e-9)
    if above.sum() < 30:
        return float("nan")
    return float(spearmanr(xs[above], ys[above]).statistic)


def censored_normal_reference(
    pairs: pd.DataFrame,
    bound: float = BOUND,
    repetitions: int = 200,
    seed: int = 20270102,
) -> dict:
    """Fit a bivariate normal censored at the bound and read its above-bound rho.

    Simulation uses the measured number of pairs, so the value is comparable
    with the measured correlation. The interval resamples whole homologous
    positions and refits, so it carries the uncertainty in the fitted
    parameters and not only simulation noise.
    """
    x = pairs.source_effect.to_numpy(float)
    y = pairs.target_effect.to_numpy(float)
    n = len(x)
    parameters = _fit_censored_normal(x, y, bound)
    rng = np.random.default_rng(seed)
    point = [
        _simulate_above_bound(parameters, n, bound, rng)
        for _ in range(max(40, repetitions // 2))
    ]
    point = [v for v in point if np.isfinite(v)]
    if not point:
        raise CensoredAgreementError("No usable censored-normal simulations")

    values, rhos = [], []
    for _ in range(repetitions):
        sample = _position_resample(pairs, rng)
        try:
            fitted = _fit_censored_normal(
                sample.source_effect.to_numpy(float),
                sample.target_effect.to_numpy(float),
                bound,
            )
        except CensoredAgreementError:
            continue
        value = _simulate_above_bound(fitted, n, bound, rng)
        if np.isfinite(value):
            values.append(value)
            rhos.append(fitted[4])
    if len(values) < repetitions // 2:
        raise CensoredAgreementError("Too few usable censored-normal repetitions")
    low, high = (float(v) for v in np.quantile(values, [0.025, 0.975]))
    m1, m2, s1, s2, rho = parameters
    return {
        "reference": "censored_bivariate_normal",
        "latent_mean_source": m1,
        "latent_mean_target": m2,
        "latent_sd_source": s1,
        "latent_sd_target": s2,
        "latent_correlation": rho,
        "latent_correlation_lower": float(np.quantile(rhos, 0.025)),
        "latent_correlation_upper": float(np.quantile(rhos, 0.975)),
        "expected_spearman_above_bound": float(np.mean(point)),
        "expected_spearman_above_bound_lower": low,
        "expected_spearman_above_bound_upper": high,
        "simulated_pairs_each_repetition": n,
        "repetitions": len(values),
        "interval_basis": "grouped bootstrap over homologous positions",
    }


def reliability_ceiling(pairs: pd.DataFrame, bound: float = BOUND) -> dict:
    """Largest correlation the reported replicate spread permits above the bound."""
    x = pairs.source_effect.to_numpy(float)
    y = pairs.target_effect.to_numpy(float)
    above = (x > bound + 1e-9) & (y > bound + 1e-9)
    subset = pairs.loc[above]
    sx = subset.source_score_uncertainty.to_numpy(float)
    sy = subset.target_score_uncertainty.to_numpy(float)
    usable = np.isfinite(sx) & np.isfinite(sy)
    if usable.sum() < 30:
        raise CensoredAgreementError(
            "Too few above-bound pairs carry a replicate standard error"
        )
    xs = subset.source_effect.to_numpy(float)[usable]
    ys = subset.target_effect.to_numpy(float)[usable]
    error_x = float(np.mean(sx[usable] ** 2))
    error_y = float(np.mean(sy[usable] ** 2))
    var_x, var_y = float(np.var(xs, ddof=1)), float(np.var(ys, ddof=1))
    if var_x <= 0 or var_y <= 0:
        raise CensoredAgreementError("Zero score variance above the bound")
    rel_x = max(0.0, min(1.0, 1.0 - error_x / var_x))
    rel_y = max(0.0, min(1.0, 1.0 - error_y / var_y))
    ceiling = float(np.sqrt(rel_x * rel_y))
    pearson = float(np.corrcoef(xs, ys)[0, 1])
    return {
        "n_above_bound_with_replicate_spread": int(usable.sum()),
        "n_above_bound": int(above.sum()),
        "mean_squared_standard_error_source": error_x,
        "mean_squared_standard_error_target": error_y,
        "score_variance_source": var_x,
        "score_variance_target": var_y,
        "reliability_source": rel_x,
        "reliability_target": rel_y,
        "reliability_ceiling": ceiling,
        "pearson_above_bound": pearson,
        "pearson_above_bound_disattenuated": (
            float(pearson / ceiling) if ceiling > 0 else float("nan")
        ),
        "spearman_above_bound": float(spearmanr(xs, ys).statistic),
    }


def run(root: Path, output: Path, repetitions: int = 200) -> dict:
    """Write the measured agreement, two reference values and the ceiling."""
    pairs, hashes = load_pairs(root)
    measured = observed_agreement(pairs)
    copula = copula_reference(pairs, repetitions=repetitions)
    censored = censored_normal_reference(pairs, repetitions=repetitions)
    ceiling = reliability_ceiling(pairs)

    table = pd.DataFrame(
        [
            {
                "quantity": "measured_spearman_all_pairs",
                "value": measured["spearman_all_pairs"],
                "lower": np.nan,
                "upper": np.nan,
            },
            {
                "quantity": "measured_spearman_above_bound",
                "value": measured["spearman_above_bound"],
                "lower": np.nan,
                "upper": np.nan,
            },
            {
                "quantity": "reference_gaussian_copula_measured_margins",
                "value": copula["expected_spearman_above_bound"],
                "lower": copula["expected_spearman_above_bound_lower"],
                "upper": copula["expected_spearman_above_bound_upper"],
            },
            {
                "quantity": "reference_censored_bivariate_normal",
                "value": censored["expected_spearman_above_bound"],
                "lower": censored["expected_spearman_above_bound_lower"],
                "upper": censored["expected_spearman_above_bound_upper"],
            },
            {
                "quantity": "reliability_ceiling_above_bound",
                "value": ceiling["reliability_ceiling"],
                "lower": np.nan,
                "upper": np.nan,
            },
            {
                "quantity": "measured_pearson_above_bound",
                "value": ceiling["pearson_above_bound"],
                "lower": np.nan,
                "upper": np.nan,
            },
            {
                "quantity": "disattenuated_pearson_above_bound",
                "value": ceiling["pearson_above_bound_disattenuated"],
                "lower": np.nan,
                "upper": np.nan,
            },
        ]
    )
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "censored_agreement_reference.csv", index=False)
    result = {
        "bound": BOUND,
        "direction_used_for_pairing": PRIMARY_DIRECTION,
        "measured": measured,
        "gaussian_copula_reference": copula,
        "censored_bivariate_normal_reference": censored,
        "reliability": ceiling,
        "note": (
            "The copula reference keeps both measured marginal distributions, "
            "including the mass at the bound, and imposes a single dependence "
            "term fitted to the measured all-pairs Spearman. The censored normal "
            "reference assumes bivariate normality before censoring. The ceiling "
            "disattenuates using reported replicate standard errors and applies "
            "to the Pearson correlation."
        ),
        "input_sha256": hashes,
    }
    (output / "censored_agreement_reference_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result
