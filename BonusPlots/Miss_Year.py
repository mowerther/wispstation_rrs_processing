"""Plot the number of missing scheduled measurements for each day.

Run from the repository root with:
    python BonusPlots/Miss_Year.py --input results/insitu_measurements.csv

The expected schedule is one measurement at 06:00, then every 15 minutes from
07:00 through 16:00 inclusive. The input must contain ``date_local`` and
``time_local`` columns; ``station`` is optional. The study period for each
station runs from its first through its last date in the CSV.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MINUTES = {6 * 60, *range(7 * 60, 16 * 60 + 1, 15)}


def _daily_missing_counts(measurements: pd.DataFrame) -> pd.DataFrame:
    """Return missing scheduled time slots per calendar day across stations."""
    required = {"date_local", "time_local"}
    missing = required.difference(measurements.columns)
    if missing:
        raise ValueError(
            "Measurements table is missing required columns: "
            + ", ".join(sorted(missing))
        )
    if measurements.empty:
        raise ValueError("Measurements table contains no rows.")
    if measurements["date_local"].isna().any():
        raise ValueError("Column 'date_local' must not contain missing values.")
    if measurements["time_local"].isna().any():
        raise ValueError("Column 'time_local' must not contain missing values.")
    if "station" in measurements.columns and measurements["station"].isna().any():
        raise ValueError("Column 'station' must not contain missing values.")

    dates = pd.to_datetime(measurements["date_local"], errors="raise").dt.normalize()
    local_times = pd.Series(
        [
            pd.Timestamp(value).tz_localize(None)
            for value in measurements["time_local"]
        ],
        index=measurements.index,
    )
    observed_minutes = local_times.dt.hour * 60 + local_times.dt.minute

    if "station" in measurements.columns:
        station_groups = measurements.groupby("station", sort=False).groups
    else:
        station_groups = {"all": measurements.index}

    missing_by_date: dict[pd.Timestamp, int] = {}
    for row_indices in station_groups.values():
        station_dates = dates.loc[row_indices]
        first_date = station_dates.min()
        last_date = station_dates.max()
        present_by_date: dict[pd.Timestamp, set[int]] = {}
        for date, minute in zip(station_dates, observed_minutes.loc[row_indices]):
            minute_of_day = int(minute)
            if minute_of_day in EXPECTED_MINUTES:
                present_by_date.setdefault(date, set()).add(minute_of_day)

        for date in pd.date_range(first_date, last_date, freq="D"):
            present = present_by_date.get(date, set())
            missing_by_date[date] = missing_by_date.get(date, 0) + len(
                EXPECTED_MINUTES - present
            )

    return pd.DataFrame(
        {
            "date": sorted(missing_by_date),
            "missing_measurements": [
                missing_by_date[date] for date in sorted(missing_by_date)
            ],
        }
    )


def plot_missing_measurements(input_path: Path, output_path: Path) -> Path:
    """Read the measurements CSV and save a daily missing-measurements bar chart."""
    measurements = pd.read_csv(input_path, low_memory=False)
    daily = _daily_missing_counts(measurements)

    figure = Figure(figsize=(12, 5))
    axes = figure.subplots()
    axes.bar(daily["date"], daily["missing_measurements"], width=0.8)
    axes.set_title("Missing scheduled measurements per day")
    axes.set_xlabel("Local date")
    axes.set_ylabel("Missing measurements")
    axes.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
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
        help="measurements CSV (default: results/insitu_measurements.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "plots" / "missing_measurements_daily.png",
        help="output image path",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    output_path = plot_missing_measurements(args.input, args.output)
    print(f"Saved missing-measurements plot to {output_path}")


if __name__ == "__main__":
    main()