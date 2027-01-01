"""Fit a substitution-indicator Ridge reference on the source assay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from betalactamase_transfer.substitution_indicator_reference import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--repetitions", type=int, default=10000)
    args = parser.parse_args()
    output = args.output_dir or (args.repo_root / "data/interim/substitution_indicator_reference")
    print(
        json.dumps(
            run(args.repo_root, output, repetitions=args.repetitions),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
