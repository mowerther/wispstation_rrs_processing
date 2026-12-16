"""Plot the distribution of QWIP scores in an in-situ measurements CSV.

Run from the repository root with:
    python BonusPlots/QWIP_dist.py --input results/insitu_measurements.csv
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
QWIP_LIMIT = 0.2
PLOT_LIMIT = 10.0


def _read_qwip_scores(input_path: Path) -> tuple[np.ndarray, int]:
    """Read finite scores, returning them with the count of missing/non-finite values."""
    measurements = pd.read_csv(input_path, low_memory=False)
    if "qwip_score" not in measurements.columns:
        raise ValueError("Measurements CSV is missing required column: qwip_score")

    scores = pd.to_numeric(measurements["qwip_score"], errors="coerce")
    invalid = measurements["qwip_score"].notna() & scores.isna()
    if invalid.any():
        raise ValueError("Column 'qwip_score' must contain numeric values or be empty.")

    finite = np.isfinite(scores.to_numpy(dtype=float))
    values = scores.to_numpy(dtype=float)[finite]
    if values.size == 0:
        raise ValueError("Measurements CSV contains no finite QWIP scores.")
    return values, int((~finite).sum())


def _scores_within_plot_range(scores: np.ndarray) -> tuple[np.ndarray, int]:
    """Keep scores within the requested plot range and count the omitted tails."""
    visible = scores[np.abs(scores) <= PLOT_LIMIT]
    return visible, int(scores.size - visible.size)


def plot_qwip_distribution(input_path: Path, output_path: Path) -> Path:
    """Save a histogram of all finite scores on a symmetric asinh x-axis."""
    scores, omitted_count = _read_qwip_scores(input_path)
    if omitted_count:
        warnings.warn(f"Excluded {omitted_count} missing or non-finite QWIP scores.")

    visible_scores, out_of_range_count = _scores_within_plot_range(scores)
    transformed_scores = np.arcsinh(visible_scores / QWIP_LIMIT)
    x_limit = float(np.arcsinh(PLOT_LIMIT / QWIP_LIMIT))
    tick_values = {-PLOT_LIMIT, -1.0, -QWIP_LIMIT, 0.0, QWIP_LIMIT, 1.0, PLOT_LIMIT}
    tick_values = sorted(tick_values)
    tick_positions = np.arcsinh(np.asarray(tick_values) / QWIP_LIMIT)

    figure, axes = plt.subplots(figsize=(10, 5))
    axes.hist(
        transformed_scores,
        bins=300,
        range=(-x_limit, x_limit),
        color="#4C78A8",
        edgecolor="white",
    )
    threshold_position = np.arcsinh(QWIP_LIMIT / QWIP_LIMIT)
    axes.axvspan(-threshold_position, threshold_position, color="green", alpha=0.1, label="QWIP pass range")
    axes.axvline(-threshold_position, color="green", linestyle="--", linewidth=1.5)
    axes.axvline(threshold_position, color="green", linestyle="--", linewidth=1.5)
    axes.set_xlim(-x_limit, x_limit)
    tick_labels = [f"{value:g}" if value != 0 else "" for value in tick_values]
    axes.set_xticks(tick_positions, tick_labels)
    axes.tick_params(axis="x", labelsize=8)
    axes.set_xlabel("QWIP score (symmetric asinh scale; linear near zero)")
    axes.set_ylabel("Number of measurements")
    axes.set_title(
        f"QWIP score distribution (n={len(visible_scores):,} shown of {len(scores):,})"
    )
    axes.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    axes.legend()
    notes = []
    if out_of_range_count:
        notes.append(f"{out_of_range_count:,} score(s) outside +/-{PLOT_LIMIT:g} omitted")
    if omitted_count:
        notes.append(f"{omitted_count:,} missing/non-finite score(s) omitted")
    if notes:
        axes.text(
            0.99,
            0.97,
            "\n".join(notes),
            transform=axes.transAxes,
            ha="right",
            va="top",
        )
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "insitu_measurements.csv",
        help="in-situ measurements CSV (default: results/insitu_measurements.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "plots" / "qwip_score_distribution.png",
        help="output plot path",
    )
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    output_path = plot_qwip_distribution(args.input, args.output)
    print(f"Saved QWIP score distribution to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())