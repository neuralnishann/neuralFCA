"""Run and save the nested cross-validation benchmark.

Usage:
    python -m src.nested_evaluation
    python -m src.nested_evaluation --outer-splits 5 --inner-splits 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .train_eval import NFCAConfig, nested_cross_validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="pima")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/metrics"))
    args = parser.parse_args()

    results = nested_cross_validate(
        NFCAConfig(dataset=args.dataset, n_epochs=args.epochs),
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results["folds"].to_csv(args.output_dir / "nested_cv_folds.csv", index=False)
    results["summary"].to_csv(args.output_dir / "nested_cv_summary.csv", index=False)
    results["selection"].to_csv(
        args.output_dir / "nested_cv_inner_selection.csv", index=False,
    )
    print(results["summary"].to_string(index=False))
    print(f"Saved nested CV tables to {args.output_dir}")


if __name__ == "__main__":
    main()
