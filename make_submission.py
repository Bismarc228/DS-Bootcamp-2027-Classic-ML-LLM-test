"""Pack model predictions into the official Bootcamp top-10 text format."""

import argparse
from pathlib import Path

import numpy as np
from solution.data import sorted_candidates
from solution.submission import write_submission

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--scores", type=Path, default=ROOT / "artifacts/test_scores.npz"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/submission-top10.txt"
    )
    parser.add_argument(
        "--csv", type=Path, help="Optionally also write search_id,item_id,score"
    )
    args = parser.parse_args()
    keys = sorted_candidates(args.data_dir)
    with np.load(args.scores, allow_pickle=False) as archive:
        count = write_submission(
            keys, archive, ROOT / "configs/final.json", args.output, args.csv
        )
    print(f"{args.output} · {count} candidates")


if __name__ == "__main__":
    main()
