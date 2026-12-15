"""Check missing values in the final measurements CSV and plot their daily share.

Run from the repository root with:
    python BonusPlots/AviData.py --input results/insitu_measurements.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]
_METADATA_COLUMNS = {"station", "file", "time_utc", "time_local", "date_local"}


def _daily_missing_percentages(measurements: pd.DataFrame) -> pd.DataFrame:
    """Return each station's daily share of missing measurement values."""
    if measurements.empty:
        raise ValueError("Measurements table contains no rows.")
    if "station" not in measurements.columns:
        raise ValueError("Measurements table is missing required column: station")
    if measurements["station"].isna().any():
        raise ValueError("Column 'station' must not contain missing values.")

    time_column = next(
        (column for column in ("date_local", "time_utc", "time_local") if column in measurements.columns),
        None,
    )
    if time_column is None:
        raise ValueError("Measurements table must contain date_local, time_utc, or time_local.")
    dates = pd.to_datetime(measurements[time_column], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(f"Column '{time_column}' contains missing or invalid timestamps.")

    data_columns = [column for column in measurements.columns if column not in _METADATA_COLUMNS]
    if not data_columns:
        raise ValueError("Measurements table contains no data columns to check.")

    missing_cells = measurements[data_columns].isna().sum(axis=1)
    daily = pd.DataFrame({
        "station": measurements["station"].astype("string"),
        "date": dates.dt.tz_convert(None).dt.normalize(),
        "missing_cells": missing_cells,
        "total_cells": len(data_columns),
    })
    summary = daily.groupby(["station", "date"], as_index=False, sort=True).agg(
        missing_cells=("missing_cells", "sum"),
        total_cells=("total_cells", "sum"),
    )
    return summary.assign(
        missing_percent=lambda frame: frame["missing_cells"] / frame["total_cells"] * 100
    )


def plot_missing_data_over_time(measurements: pd.DataFrame, output_path: Path) -> Path:
    """Save a plot of daily missing-value percentages, with one line per station."""
    daily = _daily_missing_percentages(measurements)

    figure = Figure(figsize=(10, 5))
    axes = figure.subplots()
    for station, group in daily.groupby("station", sort=True):
        axes.plot(
            group["date"],
            group["missing_percent"],
            marker="o",
            linewidth=1.5,
            label=str(station),
        )

    axes.set_title("Daily missing data in the measurements CSV")
    axes.set_xlabel("Date")
    axes.set_ylabel("Missing measurement values (%)")
    axes.set_ylim(0, 100)
    axes.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    axes.legend(title="Station")
    figure.autofmt_xdate()
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "insitu_measurements.csv",
        help="final measurements CSV (default: results/insitu_measurements.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "plots" / "missing_data_over_time.png",
        help="output plot path",
    )
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    measurements = pd.read_csv(args.input, low_memory=False)
    missing_counts = measurements.isna().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    if missing_counts.empty:
        print("No missing values found.")
    else:
        print(f"Found {int(missing_counts.sum())} missing values:")
        for column, count in missing_counts.items():
            print(f"  {column}: {int(count)}")

    output_path = plot_missing_data_over_time(measurements, args.output)
    print(f"Saved missing-data plot to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())