"""Score held-out substitutions from ESM-C alone, using no measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from betalactamase_transfer.sequence_plm_marginal_scores import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--wild-type-marginal-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or (args.repo_root / "data/interim/sequence_plm_marginal_scores")
    print(
        json.dumps(
            run(
                args.repo_root,
                output,
                device=args.device,
                masked=not args.wild_type_marginal_only,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
