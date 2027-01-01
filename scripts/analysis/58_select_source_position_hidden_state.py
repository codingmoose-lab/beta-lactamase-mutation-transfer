"""Select the ESM-C hidden-state index inside each outer position fold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from betalactamase_transfer.source_position_hidden_state_selection import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--repetitions", type=int, default=10000)
    args = parser.parse_args()
    output = args.output_dir or (args.repo_root / "data/interim/source_position_hidden_state_selection")
    print(
        json.dumps(
            run(args.repo_root, output, repetitions=args.repetitions),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
