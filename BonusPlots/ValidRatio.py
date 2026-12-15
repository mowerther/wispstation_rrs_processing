"""Plot daily percentages of measurements that fail the MAPE and QWIP thresholds.

Run from the repository root with:
    python BonusPlots/ValidRatio.py --input results/insitu_measurements.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]


def _as_bool(values: pd.Series, column: str) -> pd.Series:
    if values.isna().any():
        raise ValueError(f"Column '{column}' must not contain missing values.")
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.astype(bool)

    normalized = values.astype("string").str.strip().str.lower()
    invalid = ~normalized.isin(("true", "false"))
    if invalid.any():
        raise ValueError(f"Column '{column}' must contain only true or false values.")
    return normalized.eq("true")


def _daily_flag_percentages(measurements: pd.DataFrame) -> pd.DataFrame:
    """Return daily percentages of threshold failures across all stations."""
    required = {"date_local", "illum_reason", "qwip_ok", "qwip_score"}
    missing = required.difference(measurements.columns)
    if missing:
        raise ValueError(f"Measurements table is missing required columns: {', '.join(sorted(missing))}")
    if measurements.empty:
        raise ValueError("Measurements table contains no rows.")
    if measurements["date_local"].isna().any():
        raise ValueError("Column 'date_local' must not contain missing values.")

    dates = pd.to_datetime(measurements["date_local"], errors="raise")
    if dates.isna().any():
        raise ValueError("Column 'date_local' must not contain missing values.")

    qwip_ok = _as_bool(measurements["qwip_ok"], "qwip_ok")
    qwip_score = pd.to_numeric(measurements["qwip_score"], errors="coerce")
    invalid_scores = measurements["qwip_score"].notna() & qwip_score.isna()
    if invalid_scores.any():
        raise ValueError("Column 'qwip_score' must contain numeric values or be empty.")

    daily = pd.DataFrame({
        "date": dates.dt.normalize(),
        "mape_failed": measurements["illum_reason"].eq("MAPE_GT_THRESHOLD"),
        "qwip_failed": ~qwip_ok & np.isfinite(qwip_score),
    })
    return (
        daily.groupby("date", as_index=False, sort=True)
        .agg(
            mape_percent=("mape_failed", "mean"),
            qwip_percent=("qwip_failed", "mean"),
        )
        .assign(
            mape_percent=lambda frame: frame["mape_percent"] * 100,
            qwip_percent=lambda frame: frame["qwip_percent"] * 100,
        )
    )


def plot_daily_flag_percentages(input_path: Path, output_path: Path) -> Path:
    """Read the processing measurements table and save the two-line plot."""
    measurements = pd.read_csv(input_path, low_memory=False)
    daily = _daily_flag_percentages(measurements)

    figure = Figure(figsize=(10, 5))
    axes = figure.subplots()
    axes.plot(daily["date"], daily["mape_percent"], marker="o", linewidth=1.5, label="MAPE threshold exceeded")
    axes.plot(daily["date"], daily["qwip_percent"], marker="o", linewidth=1.5, label="QWIP threshold exceeded")
    axes.set_title("Daily percentage of measurements flagged by MAPE and QWIP")
    axes.set_xlabel("Local date")
    axes.set_ylabel("Measurements flagged (%)")
    axes.set_ylim(0, 100)
    axes.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    axes.legend()
    figure.autofmt_xdate()
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "insitu_measurements.csv",
        help="processing insitu_measurements.csv (default: results/insitu_measurements.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "plots" / "quality_flags_daily.png",
        help="output image path",
    )
    args = parser.parse_args()
    output_path = plot_daily_flag_percentages(args.input, args.output)
    print(f"Saved daily quality-flag plot to {output_path}")


if __name__ == "__main__":
    main()