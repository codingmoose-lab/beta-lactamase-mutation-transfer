"""Sequence against structural inputs in bands of catalytic-zinc distance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from betalactamase_transfer.catalytic_distance_comparison import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sequence-model", type=str, default="structure_matched_esmc_site_delta_ridge")
    parser.add_argument(
        "--structure-model", type=str, default="experimental_structure_descriptor_ridge"
    )
    parser.add_argument("--repetitions", type=int, default=10000)
    parser.add_argument("--prediction-column", type=str, default=None)
    args = parser.parse_args()
    output = args.output_dir or (args.repo_root / "data/interim/catalytic_distance_comparison")
    print(
        json.dumps(
            run(
                args.repo_root,
                output,
                sequence_model=args.sequence_model,
                structure_model=args.structure_model,
                repetitions=args.repetitions,
                prediction_column=args.prediction_column,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
