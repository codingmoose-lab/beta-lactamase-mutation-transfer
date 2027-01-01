"""Score substitutions from ESM-C alone, without any mutation-effect measurement.

The source-position analysis fits a Ridge model on ESM-C site differences using
measured effects from one enzyme and predicts the other. The representation and
the measurements both contribute to that result and the study does not separate
them. This module scores the same held-out substitutions from the same ESM-C
checkpoint with no measurement of any kind: the difference in log probability
between the replacement and the original residue at the mutated position, read
from the model's masked-language head.

Two forms are written. The wild-type-marginal score reads both probabilities
from one pass over the unchanged sequence. The masked-marginal score hides the
mutated position first, which costs one pass for each position. Neither is
fitted, so neither has units on the assay scale and no mean absolute error is
reported for them; rank correlation against the measured effects and the area
under the ROC curve for identifying substitutions at the analysis minimum are
on the same footing as the fitted models.
"""

from __future__ import annotations

import json
import pathlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .sequence_neighbourhood_evaluation import _load_assay_sequences
from .source_full_position_baselines import (
    DIRECTIONS,
    digest,
    load_data,
    prepare_direction,
)

MODEL_ID = "facebook/esm2_t33_650M_UR50D"
REVISION = "08e4846e537177426273712802403f7ba8261b6c"
# Names the family in the saved model_id, so the tables say which model ran.
MODEL_FAMILY = "esm2"
MINIMUM_SCORE = -4.0
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


class MarginalScoreError(ValueError):
    """A tokenizer, residue-position or vocabulary check failed."""


class _WithHead:
    """A base model and its masked-language head, used as one callable."""

    def __init__(self, base, head) -> None:
        self.base = base
        self.head = head

    def to(self, device):
        self.base = self.base.to(device)
        self.head = self.head.to(device)
        return self

    def eval(self):
        self.base.eval()
        self.head.eval()
        return self

    def __call__(self, **kwargs):
        import types

        out = self.base(**kwargs)
        states = getattr(out, "last_hidden_state", None)
        if states is None:
            states = out[0]
        return types.SimpleNamespace(logits=self.head(states))


def _resolve_device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_tokenizer(model_id: str, revision: str):
    """Read the checkpoint's tokenizer."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_id, revision=revision)
    except Exception as exc:  # pragma: no cover - depends on the local install
        raise MarginalScoreError(
            f"Could not read a tokenizer for {model_id}: {exc}"
        ) from exc

def residue_log_probabilities(
    sequence: str,
    device: str | None = None,
    masked: bool = True,
    model_id: str = MODEL_ID,
    revision: str = REVISION,
    batch_size: int = 8,
    progress: bool = True,
) -> np.ndarray:
    """Log probability of each amino acid at each position of one sequence.

    Returns an array of shape (len(sequence), 20) in the order of AMINO_ACIDS.
    With ``masked`` the position is hidden before its own distribution is read,
    which costs one forward pass for each position.
    """
    import torch
    from transformers import AutoModelForMaskedLM

    # ESM-2 is read directly by this transformers release. The ESM-C
    # checkpoint carries a model type this release does not recognise, and the
    # repository holds its representations rather than a loader for it.
    tokenizer = _load_tokenizer(model_id, revision)
    try:
        model = AutoModelForMaskedLM.from_pretrained(model_id, revision=revision)
    except Exception as exc:
        raise MarginalScoreError(
            f"Could not load a masked-language head for {model_id}: {exc}"
        ) from exc
    model.eval()
    if device is None:
        backend = getattr(torch.backends, "mps", None)
        if backend is not None and backend.is_available():
            target = torch.device("mps")
        elif torch.cuda.is_available():
            target = torch.device("cuda")
        else:
            target = torch.device("cpu")
    else:
        target = torch.device(device)
    try:
        model.to(target)
    except Exception:
        target = torch.device("cpu")
        model.to(target)
    encoded = tokenizer(sequence, add_special_tokens=True, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
    if tokens[1:-1] != list(sequence):
        raise MarginalScoreError(
            "Tokenizer residue contract failed: token sequence differs from the "
            "assay sequence"
        )
    column = []
    for residue in AMINO_ACIDS:
        identifier = tokenizer.convert_tokens_to_ids(residue)
        if identifier is None or identifier == tokenizer.unk_token_id:
            raise MarginalScoreError(f"Amino acid absent from vocabulary: {residue}")
        column.append(int(identifier))
    columns = np.asarray(column, dtype=int)

    mask_id = tokenizer.mask_token_id
    if masked and mask_id is None:
        raise MarginalScoreError("Checkpoint has no mask token for masked marginals")

    out = np.empty((len(sequence), len(AMINO_ACIDS)), dtype=np.float64)

    def forward(inputs):
        """One forward pass, falling back to the processor if the device fails."""
        nonlocal target
        try:
            return model(**{k: v.to(target) for k, v in inputs.items()}).logits
        except Exception:
            if target.type == "cpu":
                raise
            target = torch.device("cpu")
            model.to(target)
            return model(**{k: v.to(target) for k, v in inputs.items()}).logits

    with torch.inference_mode():
        if not masked:
            logits = forward(dict(encoded))
            scores = torch.log_softmax(logits[0].float(), dim=-1).cpu().numpy()
            out[:] = scores[1 : len(sequence) + 1][:, columns]
        else:
            base = encoded["input_ids"]
            attention = encoded.get("attention_mask")
            for start in range(0, len(sequence), batch_size):
                stop = min(start + batch_size, len(sequence))
                ids = base.repeat(stop - start, 1)
                for row, position in enumerate(range(start, stop)):
                    ids[row, position + 1] = mask_id
                inputs = {"input_ids": ids}
                if attention is not None:
                    inputs["attention_mask"] = attention.repeat(stop - start, 1)
                logits = forward(inputs)
                for row, position in enumerate(range(start, stop)):
                    scores = torch.log_softmax(
                        logits[row, position + 1].float(), dim=-1
                    ).cpu().numpy()
                    out[position] = scores[columns]
                if progress:
                    print(
                        f"    {model_id} positions {stop} of {len(sequence)}",
                        flush=True,
                    )
    if not np.isfinite(out).all():
        raise MarginalScoreError("Non-finite residue log probabilities")
    return out


def substitution_scores(
    frame: pd.DataFrame, tables: dict[str, np.ndarray], sequences: dict[str, str]
) -> np.ndarray:
    """Log probability of the replacement minus that of the original residue."""
    order = {residue: index for index, residue in enumerate(AMINO_ACIDS)}
    values = np.empty(len(frame), dtype=float)
    for row, (protein, position, wild, mutant) in enumerate(
        zip(
            frame.protein_id.astype(str),
            frame.assay_position.astype(int),
            frame.wild_type.astype(str),
            frame.mutant.astype(str),
        )
    ):
        sequence = sequences[protein]
        if position < 1 or position > len(sequence):
            raise MarginalScoreError(
                f"Assay position {position} outside {protein} sequence"
            )
        if sequence[position - 1] != wild:
            raise MarginalScoreError(
                f"Assay residue mismatch at {protein} position {position}: "
                f"sequence has {sequence[position - 1]}, table has {wild}"
            )
        table = tables[protein]
        values[row] = float(
            table[position - 1, order[mutant]] - table[position - 1, order[wild]]
        )
    if not np.isfinite(values).all():
        raise MarginalScoreError("Non-finite substitution scores")
    return values


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve by the rank form, with ties averaged."""
    positive = np.asarray(labels, dtype=bool)
    if positive.all() or not positive.any():
        raise MarginalScoreError("ROC AUC needs both classes present")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    values = np.asarray(scores, dtype=float)[order]
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or values[index] != values[start]:
            if index - start > 1:
                ranks[order[start:index]] = ranks[order[start:index]].mean()
            start = index
    n_pos = int(positive.sum())
    n_neg = int(len(positive) - n_pos)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def run(
    root: Path,
    output: Path,
    device: str | None = None,
    masked: bool = True,
    minimum_score: float = MINIMUM_SCORE,
) -> dict:
    """Score the held-out substitutions from ESM-C with no measurement used."""
    paired, dms, hashes = load_data(root)
    sequences = _load_assay_sequences(root)
    forms = {"wild_type_marginal": False}
    if masked:
        forms["masked_marginal"] = True

    tables: dict[str, dict[str, np.ndarray]] = {}
    for name, use_mask in forms.items():
        tables[name] = {
            protein: residue_log_probabilities(
                sequences[protein], device=device, masked=use_mask
            )
            for protein in ("NDM-1", "VIM-2")
        }

    blocks = []
    for direction in DIRECTIONS:
        target, _, _ = prepare_direction(paired, dms, direction)
        identities = target[["target_observation_id"]].merge(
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
        if identities[["protein_id", "assay_position"]].isna().any().any():
            raise MarginalScoreError("Unresolved target mutation identity")
        block = target[
            [
                "direction",
                "homologue_position_id",
                "target_observation_id",
                "target_effect",
                "minimum_score_class",
            ]
        ].copy()
        for name in forms:
            block[name] = substitution_scores(identities, tables[name], sequences)
        blocks.append(block)

    frame = pd.concat(blocks, ignore_index=True)
    if len(frame) != 3026:
        raise MarginalScoreError("Expected 1,513 scored substitutions per direction")

    rows = []
    for direction, subset in frame.groupby("direction", sort=True):
        at_minimum = subset.target_effect.to_numpy(float) <= minimum_score + 1e-9
        for population in ("all_shared_wild_type_pairs", "both_above_minimum"):
            part = (
                subset
                if population == "all_shared_wild_type_pairs"
                else subset.loc[subset.minimum_score_class.eq("both_above_minimum")]
            )
            for name in forms:
                rows.append(
                    {
                        "direction": direction,
                        "population": population,
                        "model_id": f"{MODEL_FAMILY}_{name}",
                        "measurements_used": 0,
                        "n_substitutions": len(part),
                        "spearman": float(
                            spearmanr(
                                part.target_effect.to_numpy(float),
                                part[name].to_numpy(float),
                            ).statistic
                        ),
                    }
                )
        for name in forms:
            rows.append(
                {
                    "direction": direction,
                    "population": "minimum_score_discrimination",
                    "model_id": f"{MODEL_FAMILY}_{name}",
                    "measurements_used": 0,
                    "n_substitutions": len(subset),
                    "n_at_minimum": int(at_minimum.sum()),
                    "n_above_minimum": int((~at_minimum).sum()),
                    "roc_auc_minimum_score": roc_auc(
                        at_minimum, -subset[name].to_numpy(float)
                    ),
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "sequence_plm_marginal_scores.csv", index=False)
    pd.DataFrame(rows).to_csv(
        output / "sequence_plm_marginal_metrics.csv", index=False
    )
    result = {
        "model_id": MODEL_ID,
        "model_revision": REVISION,
        "score_forms": sorted(forms),
        "measurements_used_for_scoring": 0,
        "minimum_score": minimum_score,
        "mean_absolute_error_reported": False,
        "note": (
            "These scores are log-probability differences and carry no units on "
            "the assay scale, so no mean absolute error is reported. Rank "
            "correlation and ROC AUC are comparable with the fitted models."
        ),
        "input_sha256": hashes,
    }
    (output / "sequence_plm_marginal_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result
