"""Agreement between NDM-1 and VIM-2 across ampicillin concentrations.

The paired comparison in the study puts NDM-1 at 256 micrograms per millilitre
against VIM-2 at 128, so part of any disagreement could follow from the
concentration rather than from the enzymes. VIM-2 was also measured at 256 in
the 2022 concentration series, so the comparison can be made at one
concentration.

Two things differ between the published pairing and a matched one: the
concentration, and the VIM-2 series that supplies it. VIM-2 at 128 appears in
both series, so both can be held against NDM-1 in turn and the two effects read
apart. This module enumerates every VIM-2 ampicillin condition at 37 degrees,
pairs each against the NDM-1 condition the study used, and marks which row is
the published comparison.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .source_full_position_baselines import MATCHED, SOURCE, digest

CORRESPONDENCE = "data/interim/residue_evidence/homologue_position_correspondence.csv"
MINIMUM_SCORE = -4.0
TEMPERATURE = 37.0
PRIMARY_DIRECTION = "NDM-1_to_VIM-2"


class MatchedConcentrationError(ValueError):
    """A concentration, assay or position-correspondence check failed."""


def load_inputs(root: Path):
    paths = {
        "observations": root / SOURCE,
        "correspondence": root / CORRESPONDENCE,
        "paired": root / MATCHED,
    }
    for name, path in paths.items():
        if not path.is_file():
            raise MatchedConcentrationError(f"Required table absent ({name}): {path}")
    columns = [
        "observation_id",
        "assay_id",
        "protein_id",
        "assay_position",
        "wild_type",
        "mutant",
        "score_analysis",
        "score_original",
        "antibiotic",
        "concentration",
        "temperature_c",
    ]
    observations = pd.read_csv(
        paths["observations"],
        usecols=columns,
        dtype={"observation_id": str, "assay_id": str},
        low_memory=False,
    )
    correspondence = pd.read_csv(paths["correspondence"])
    for needed in (
        "ndm_assay_position",
        "vim_assay_position",
        "same_wild_type_residue",
    ):
        if needed not in correspondence.columns:
            raise MatchedConcentrationError(
                f"Position correspondence lacks column: {needed}"
            )
    paired = pd.read_csv(
        paths["paired"],
        dtype={"source_observation_id": str, "target_observation_id": str},
        low_memory=False,
    )
    hashes = {k: digest(v) for k, v in zip(
        (SOURCE, CORRESPONDENCE, MATCHED),
        (paths["observations"], paths["correspondence"], paths["paired"]),
    )}
    return observations, correspondence, paired, hashes


def published_conditions(observations: pd.DataFrame, paired: pd.DataFrame) -> dict:
    """The exact NDM-1 and VIM-2 conditions behind the study's paired table."""
    rows = paired.loc[paired.direction.eq(PRIMARY_DIRECTION)]
    if rows.empty:
        raise MatchedConcentrationError(f"Paired table has no {PRIMARY_DIRECTION}")
    fields = ["assay_id", "protein_id", "antibiotic", "concentration", "temperature_c"]
    out = {}
    for side, column in (("ndm", "source_observation_id"), ("vim", "target_observation_id")):
        found = observations.loc[
            observations.observation_id.isin(set(rows[column])), fields
        ].drop_duplicates()
        if len(found) != 1:
            raise MatchedConcentrationError(
                f"Paired {side} observations span {len(found)} conditions, expected one"
            )
        out[side] = found.iloc[0].to_dict()
    return out


def condition_rows(
    observations: pd.DataFrame,
    protein: str,
    concentration: float,
    assay_id: str,
    antibiotic: str = "AMP",
    temperature: float = TEMPERATURE,
) -> pd.DataFrame:
    """One protein, one assay, one antibiotic, one concentration, one temperature."""
    rows = observations.loc[
        observations.protein_id.eq(protein)
        & observations.assay_id.astype(str).eq(str(assay_id))
        & observations.antibiotic.eq(antibiotic)
        & np.isclose(
            pd.to_numeric(observations.concentration, errors="coerce"),
            concentration, atol=1e-9, rtol=0)
        & np.isclose(
            pd.to_numeric(observations.temperature_c, errors="coerce"),
            temperature, atol=1e-9, rtol=0)
    ].copy()
    if rows.empty:
        raise MatchedConcentrationError(
            f"No {protein} rows for assay {assay_id} at {concentration} "
            f"micrograms per millilitre, {temperature} degrees"
        )
    if rows.duplicated(["assay_position", "wild_type", "mutant"]).any():
        raise MatchedConcentrationError(
            f"Repeated {protein} records within assay {assay_id} at {concentration}"
        )
    return rows


def pair_substitutions(
    correspondence: pd.DataFrame, ndm: pd.DataFrame, vim: pd.DataFrame
) -> pd.DataFrame:
    """Equivalent substitutions at positions carrying the same original residue."""
    shared = correspondence.loc[correspondence.same_wild_type_residue.astype(bool)]
    if shared.empty:
        raise MatchedConcentrationError("No positions share a wild-type residue")
    keys = shared[["ndm_assay_position", "vim_assay_position"]].drop_duplicates()
    left = ndm.merge(
        keys, left_on="assay_position", right_on="ndm_assay_position", how="inner"
    )
    paired = left.merge(
        vim,
        left_on=["vim_assay_position", "wild_type", "mutant"],
        right_on=["assay_position", "wild_type", "mutant"],
        how="inner",
        suffixes=("_ndm", "_vim"),
        validate="one_to_one",
    )
    if paired.empty:
        raise MatchedConcentrationError("No equivalent substitutions paired")
    return paired


def agreement(paired: pd.DataFrame, minimum_score: float = MINIMUM_SCORE) -> dict:
    """The three correlations the study reports, on this paired population."""
    original_ndm = paired.score_original_ndm.to_numpy(float)
    original_vim = paired.score_original_vim.to_numpy(float)
    bounded_ndm = paired.score_analysis_ndm.to_numpy(float)
    bounded_vim = paired.score_analysis_vim.to_numpy(float)
    usable = np.isfinite(original_ndm) & np.isfinite(original_vim)
    above = (bounded_ndm > minimum_score + 1e-9) & (bounded_vim > minimum_score + 1e-9)
    if above.sum() < 30:
        raise MatchedConcentrationError("Too few above-minimum pairs")
    return {
        "n_pairs": int(len(paired)),
        "n_positions": int(paired.ndm_assay_position.nunique()),
        "n_above_minimum_both": int(above.sum()),
        "n_at_minimum_both": int(
            ((bounded_ndm <= minimum_score + 1e-9)
             & (bounded_vim <= minimum_score + 1e-9)).sum()),
        "spearman_original": (
            float(spearmanr(original_ndm[usable], original_vim[usable]).statistic)
            if usable.sum() >= 30 else float("nan")),
        "spearman_bounded": float(spearmanr(bounded_ndm, bounded_vim).statistic),
        "spearman_above_minimum": float(
            spearmanr(bounded_ndm[above], bounded_vim[above]).statistic),
    }


def position_interval(
    paired: pd.DataFrame, statistic: str, repetitions: int, seed_label: str,
    minimum_score: float = MINIMUM_SCORE,
) -> tuple[float, float]:
    """Grouped bootstrap over positions, as the study's other intervals use."""
    groups = paired.ndm_assay_position.astype(str).to_numpy()
    index = [np.flatnonzero(groups == p) for p in sorted(set(groups))]
    rng = np.random.default_rng(
        int(hashlib.sha256(seed_label.encode()).hexdigest()[:8], 16))
    values = []
    for _ in range(repetitions):
        picked = np.concatenate(
            [index[j] for j in rng.integers(len(index), size=len(index))])
        try:
            value = agreement(paired.iloc[picked], minimum_score)[statistic]
        except MatchedConcentrationError:
            continue
        if np.isfinite(value):
            values.append(value)
    if len(values) < repetitions // 2:
        raise MatchedConcentrationError("Too few usable bootstrap repetitions")
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def run(root: Path, output: Path, repetitions: int = 10000) -> dict:
    """Pair NDM-1 against every VIM-2 ampicillin condition at 37 degrees."""
    observations, correspondence, paired_table, hashes = load_inputs(root)
    published = published_conditions(observations, paired_table)
    ndm = condition_rows(
        observations, "NDM-1",
        float(published["ndm"]["concentration"]), published["ndm"]["assay_id"])

    vim_all = observations.loc[
        observations.protein_id.eq("VIM-2")
        & observations.antibiotic.eq("AMP")
        & np.isclose(pd.to_numeric(observations.temperature_c, errors="coerce"),
                     TEMPERATURE, atol=1e-9, rtol=0)
    ]
    settings = (
        vim_all[["assay_id", "concentration"]]
        .drop_duplicates()
        .sort_values(["assay_id", "concentration"])
    )
    if settings.empty:
        raise MatchedConcentrationError("No VIM-2 ampicillin conditions at 37 degrees")

    rows, kept = [], {}
    for assay_id, concentration in settings.itertuples(index=False):
        try:
            vim = condition_rows(observations, "VIM-2", float(concentration), assay_id)
            pairs = pair_substitutions(correspondence, ndm, vim)
            values = agreement(pairs)
        except MatchedConcentrationError as error:
            rows.append({
                "vim_assay_id": str(assay_id),
                "vim_concentration": float(concentration),
                "skipped": str(error),
            })
            continue
        is_published = (
            str(assay_id) == str(published["vim"]["assay_id"])
            and np.isclose(float(concentration),
                           float(published["vim"]["concentration"]),
                           atol=1e-9, rtol=0))
        matched = np.isclose(float(concentration),
                             float(published["ndm"]["concentration"]),
                             atol=1e-9, rtol=0)
        label = f"{assay_id}_{concentration:g}"
        record = {
            "vim_assay_id": str(assay_id),
            "vim_concentration": float(concentration),
            "ndm_assay_id": str(published["ndm"]["assay_id"]),
            "ndm_concentration": float(published["ndm"]["concentration"]),
            "is_published_comparison": bool(is_published),
            "is_matched_concentration": bool(matched),
            **values,
        }
        for statistic in ("spearman_bounded", "spearman_above_minimum"):
            low, high = position_interval(
                pairs, statistic, repetitions, f"{label}|{statistic}")
            record[f"{statistic}_ci_lower"] = low
            record[f"{statistic}_ci_upper"] = high
        rows.append(record)
        kept[label] = pairs

    table = pd.DataFrame(rows)
    usable = table.loc[table.get("skipped").isna()] if "skipped" in table else table

    def pick(mask) -> dict | None:
        found = usable.loc[mask]
        return found.iloc[0].to_dict() if len(found) else None

    reference = pick(usable.is_published_comparison) if len(usable) else None
    same_series_matched = None
    concentration_effect = None
    if reference is not None:
        matched_same_series = usable.loc[
            usable.is_matched_concentration & usable.vim_assay_id.ne(reference["vim_assay_id"])]
        if len(matched_same_series):
            target = matched_same_series.iloc[0]
            bridge = usable.loc[
                usable.vim_assay_id.eq(target.vim_assay_id)
                & np.isclose(usable.vim_concentration, reference["vim_concentration"],
                             atol=1e-9, rtol=0)]
            same_series_matched = target.to_dict()
            if len(bridge):
                b = bridge.iloc[0]
                concentration_effect = {
                    "series_held_fixed": str(target.vim_assay_id),
                    "from_concentration": float(b.vim_concentration),
                    "to_concentration": float(target.vim_concentration),
                    **{f"{s}_shift": float(target[s] - b[s])
                       for s in ("spearman_original", "spearman_bounded",
                                 "spearman_above_minimum")},
                }

    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "matched_concentration_agreement.csv", index=False)
    for label, pairs in kept.items():
        pairs[[
            "ndm_assay_position", "vim_assay_position", "wild_type", "mutant",
            "score_original_ndm", "score_original_vim",
            "score_analysis_ndm", "score_analysis_vim",
        ]].to_csv(output / f"matched_concentration_pairs_{label}.csv", index=False)

    result = {
        "antibiotic": "AMP",
        "temperature_c": TEMPERATURE,
        "minimum_score": MINIMUM_SCORE,
        "published_conditions": {
            k: {kk: (float(vv) if kk in ("concentration", "temperature_c") else str(vv))
                for kk, vv in v.items()}
            for k, v in published.items()},
        "conditions_compared": int(len(usable)),
        "published_comparison": reference,
        "matched_concentration_comparison": same_series_matched,
        "concentration_effect_with_series_held_fixed": concentration_effect,
        "note": (
            "VIM-2 ampicillin at 128 micrograms per millilitre appears in more "
            "than one series, so each assay is paired separately. The published "
            "comparison and a matched-concentration comparison differ in both "
            "concentration and series; the concentration effect with the series "
            "held fixed isolates the part that the concentration accounts for."),
        "bootstrap_repetitions": repetitions,
        "input_sha256": hashes,
    }
    (output / "matched_concentration_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    return result
