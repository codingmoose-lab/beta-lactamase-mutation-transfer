"""Reference values and reliability ceiling for the above-minimum agreement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from betalactamase_transfer.censored_agreement_reference import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--repetitions", type=int, default=200)
    args = parser.parse_args()
    output = args.output_dir or (args.repo_root / "data/interim/censored_agreement_reference")
    print(
        json.dumps(
            run(args.repo_root, output, repetitions=args.repetitions),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
