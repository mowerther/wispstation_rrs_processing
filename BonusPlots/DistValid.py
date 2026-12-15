"""Plot the daily percentage of measurements that pass all quality criteria.

#wisp-rrs process examples/genf26 --out results/genf26
python BonusPlots/DistValid.py --input results/genf26/insitu_measurements.csv

Run from the repository root with:
    python BonusPlots/DistValid.py --input results/insitu_measurements.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]


def _daily_valid_percentages(measurements: pd.DataFrame) -> pd.DataFrame:
    """Return one valid-measurement percentage per station and local date."""
    required = {"station", "date_local", "insitu_usable"}
    missing = required.difference(measurements.columns)
    if missing:
        raise ValueError(f"Measurements table is missing required columns: {', '.join(sorted(missing))}")
    if measurements.empty:
        raise ValueError("Measurements table contains no rows.")
    if measurements[["station", "date_local", "insitu_usable"]].isna().any().any():
        raise ValueError("Required measurement columns must not contain missing values.")
    if measurements["station"].astype("string").str.strip().eq("").any():
        raise ValueError("Column 'station' must not contain empty values.")

    usable = measurements["insitu_usable"]
    if pd.api.types.is_bool_dtype(usable.dtype):
        valid = usable
    else:
        normalized = usable.astype("string").str.strip().str.lower()
        invalid = ~normalized.isin(("true", "false"))
        if invalid.any():
            raise ValueError("Column 'insitu_usable' must contain only true or false values.")
        valid = normalized.eq("true")

    daily = pd.DataFrame({
        "station": measurements["station"],
        "date": pd.to_datetime(measurements["date_local"], errors="raise").dt.normalize(),
        "valid": valid,
    })
    return (
        daily.groupby(["station", "date"], as_index=False, sort=True)
        .agg(valid_percent=("valid", "mean"))
        .assign(valid_percent=lambda frame: frame["valid_percent"] * 100)
    )


def plot_daily_valid_measurements(input_path: Path, output_path: Path) -> Path:
    """Read the processing measurements table and save the daily validity plot."""
    measurements = pd.read_csv(input_path, low_memory=False)
    daily = _daily_valid_percentages(measurements)

    figure = Figure(figsize=(10, 5))
    axes = figure.subplots()
    for station, group in daily.groupby("station", sort=True):
        axes.plot(group["date"], group["valid_percent"], marker="o", linestyle="None", label=str(station))

    axes.set_title("Daily percentage of valid measurements")
    axes.set_xlabel("Local date")
    axes.set_ylabel("Valid measurements (%)")
    axes.set_ylim(0, 100)
    axes.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    axes.legend(title="Station")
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
        default=ROOT / "results" / "plots" / "valid_measurements_daily.png",
        help="output image path",
    )
    args = parser.parse_args()
    output_path = plot_daily_valid_measurements(args.input, args.output)
    print(f"Saved daily valid-measurement plot to {output_path}")


if __name__ == "__main__":
    main()
