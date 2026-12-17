"""Plot scheduled measurement availability as a date/time heatmap.

Run from the repository root with:
    python BonusPlots/dist_miss.py --input results/insitu_measurements.csv

The schedule is one measurement at 06:00, then every 15 minutes from 07:00
through 16:00 UTC inclusive. Each station's active period runs from its first
through its last UTC date in the CSV.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]
START_MINUTE = 6 * 60
END_MINUTE = 16 * 60
PIXEL_INTERVAL_MINUTES = 15
PIXEL_MINUTES = tuple(range(START_MINUTE, END_MINUTE + 1, PIXEL_INTERVAL_MINUTES))
EXPECTED_MINUTES = frozenset(
    {START_MINUTE, *range(7 * 60, END_MINUTE + 1, PIXEL_INTERVAL_MINUTES)}
)
STATUS_COLORS = ("white", "green", "red")
STATUS_LABELS = ("No measurement scheduled", "Measurement available", "Missing measurement")


def _availability_status_grid(measurements: pd.DataFrame) -> pd.DataFrame:
    """Return UTC scheduled-slot availability for every station and date."""
    if measurements.empty:
        raise ValueError("Measurements table contains no rows.")
    required = {"time_utc"}
    missing = required.difference(measurements.columns)
    if missing:
        raise ValueError(
            "Measurements table is missing required columns: "
            + ", ".join(sorted(missing))
        )
    if measurements["time_utc"].isna().any():
        raise ValueError("Column 'time_utc' must not contain missing values.")
    if "station" in measurements.columns and measurements["station"].isna().any():
        raise ValueError("Column 'station' must not contain missing values.")

    measurements = measurements.reset_index(drop=True)
    timestamps = pd.to_datetime(
        measurements["time_utc"],
        format="ISO8601",
        errors="coerce",
        utc=True,
    )
    if timestamps.isna().any():
        raise ValueError("Column 'time_utc' contains missing or invalid timestamps.")
    timestamps = timestamps.dt.tz_convert(None)
    dates = timestamps.dt.normalize()
    minutes = timestamps.dt.hour * 60 + timestamps.dt.minute
    stations = (
        measurements["station"].astype("string")
        if "station" in measurements.columns
        else pd.Series("all", index=measurements.index, dtype="string")
    )
    data = pd.DataFrame(
        {"station": stations, "date": dates, "minute": minutes}
    )

    all_dates = pd.date_range(data["date"].min(), data["date"].max(), freq="D")
    station_names = sorted(data["station"].unique())
    full_index = pd.MultiIndex.from_product(
        [station_names, all_dates, PIXEL_MINUTES],
        names=["station", "date", "minute"],
    )
    status = pd.Series(0, index=full_index, dtype="int8")

    for station, period in data.groupby("station", sort=True)["date"].agg(["min", "max"]).iterrows():
        active_dates = pd.date_range(period["min"], period["max"], freq="D")
        scheduled_index = pd.MultiIndex.from_product(
            [[station], active_dates, sorted(EXPECTED_MINUTES)],
            names=full_index.names,
        )
        status.loc[scheduled_index] = 2

    available = data[data["minute"].isin(EXPECTED_MINUTES)].drop_duplicates(
        ["station", "date", "minute"]
    )
    available_index = pd.MultiIndex.from_frame(
        available[["station", "date", "minute"]]
    )
    status.loc[available_index] = 1
    return status.rename("status").reset_index()


def plot_measurement_availability(
    measurements: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Save a heatmap with green available, red missing, and white unscheduled slots."""
    grid = _availability_status_grid(measurements)
    stations = sorted(grid["station"].unique())
    dates = pd.date_range(grid["date"].min(), grid["date"].max(), freq="D")
    date_start = mdates.date2num(dates[0].to_pydatetime())
    date_end = date_start + len(dates)
    figure = Figure(
        figsize=(14, max(4, 3 * len(stations))),
        layout="constrained",
    )
    axes_array = figure.subplots(len(stations), 1, sharex=True, sharey=True, squeeze=False)
    axes = axes_array[:, 0]
    image = None
    for axis, station in zip(axes, stations):
        station_grid = (
            grid[grid["station"] == station]
            .pivot(index="minute", columns="date", values="status")
            .reindex(index=PIXEL_MINUTES, columns=dates, fill_value=0)
        )
        image = axis.imshow(
            station_grid.to_numpy(),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(
                date_start,
                date_end,
                (START_MINUTE - PIXEL_INTERVAL_MINUTES / 2) / 60,
                (END_MINUTE + PIXEL_INTERVAL_MINUTES / 2) / 60,
            ),
            cmap=ListedColormap(STATUS_COLORS),
            norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], len(STATUS_COLORS)),
        )
        axis.set_ylabel(f"{station}\nUTC time")
        tick_hours = range(START_MINUTE // 60, END_MINUTE // 60 + 1)
        axis.set_yticks(tick_hours, [f"{hour:02d}:00" for hour in tick_hours])
        axis.set_ylim(
            (START_MINUTE - PIXEL_INTERVAL_MINUTES / 2) / 60,
            (END_MINUTE + PIXEL_INTERVAL_MINUTES / 2) / 60,
        )

    axes[-1].set_xlabel("Date (UTC)")
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    figure.suptitle("Measurement availability by date and UTC time (06:00-16:00)")
    colorbar = figure.colorbar(image, ax=axes.tolist(), ticks=range(len(STATUS_LABELS)))
    colorbar.ax.set_yticklabels(STATUS_LABELS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    return output_path


def main(argv: list[str] | None = None) -> int:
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
        default=ROOT / "results" / "plots" / "measurement_availability_heatmap.png",
        help="output plot path",
    )
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    measurements = pd.read_csv(args.input, low_memory=False)
    output_path = plot_measurement_availability(measurements, args.output)
    print(f"Saved measurement-availability heatmap to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())