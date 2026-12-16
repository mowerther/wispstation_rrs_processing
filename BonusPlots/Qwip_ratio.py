"""Plot QWIP pass/fail status on a date/time grid.

Run from the repository root with:
    python BonusPlots/Qwip_ratio.py --input results/insitu_measurements.csv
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
STATUS_COLORS = ("white", "green", "red")
STATUS_LABELS = ("Measurement unavailable", "QWIP pass", "QWIP fail")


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


def _qwip_status_grid(measurements: pd.DataFrame) -> pd.DataFrame:
    """Return each station's QWIP pass/fail status on a 15-minute UTC grid."""
    if measurements.empty:
        raise ValueError("Measurements table contains no rows.")
    required = {"station", "qwip_ok"}
    missing = required.difference(measurements.columns)
    if missing:
        raise ValueError(f"Measurements table is missing required columns: {', '.join(sorted(missing))}")
    if measurements["station"].isna().any():
        raise ValueError("Column 'station' must not contain missing values.")

    time_column = next(
        (column for column in ("time_utc", "time_local") if column in measurements.columns),
        None,
    )
    if time_column is None:
        raise ValueError("Measurements table must contain time_utc or time_local.")
    timestamps = pd.to_datetime(measurements[time_column], errors="coerce", utc=True)
    if timestamps.isna().any():
        raise ValueError(f"Column '{time_column}' contains missing or invalid timestamps.")
    timestamps = timestamps.dt.tz_convert(None)

    qwip_ok = _as_bool(measurements["qwip_ok"], "qwip_ok")
    minute = timestamps.dt.hour * 60 + timestamps.dt.minute
    status = 2 - qwip_ok.astype("int8")
    data = pd.DataFrame({
        "station": measurements["station"].astype("string"),
        "date": timestamps.dt.normalize(),
        "minute": minute,
        "status": status,
    })
    daytime = data[data["minute"].between(START_MINUTE, END_MINUTE, inclusive="left")].copy()
    daytime["minute"] = (
        (daytime["minute"] - START_MINUTE) // PIXEL_INTERVAL_MINUTES
    ) * PIXEL_INTERVAL_MINUTES + START_MINUTE
    summary = daytime.groupby(["station", "date", "minute"], as_index=False, sort=True).agg(
        status=("status", "first")
    )

    all_dates = pd.date_range(data["date"].min(), data["date"].max(), freq="D")
    stations = sorted(data["station"].unique())
    minutes = range(START_MINUTE, END_MINUTE, PIXEL_INTERVAL_MINUTES)
    full_index = pd.MultiIndex.from_product(
        [stations, all_dates, minutes],
        names=["station", "date", "minute"],
    )
    return (
        summary.set_index(["station", "date", "minute"])
        .reindex(full_index)
        .assign(status=lambda frame: frame["status"].fillna(0).astype("int8"))
        .reset_index()
    )


def plot_qwip_ratio(measurements: pd.DataFrame, output_path: Path) -> Path:
    """Save a QWIP pass/fail heatmap with dates and UTC time axes."""
    grid = _qwip_status_grid(measurements)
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
            .reindex(
                index=range(START_MINUTE, END_MINUTE, PIXEL_INTERVAL_MINUTES),
                columns=dates,
                fill_value=0,
            )
        )
        image = axis.imshow(
            station_grid.to_numpy(),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(date_start, date_end, START_MINUTE / 60, END_MINUTE / 60),
            cmap=ListedColormap(STATUS_COLORS),
            norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], len(STATUS_COLORS)),
        )
        axis.set_ylabel(f"{station}\nUTC time")
        tick_hours = range(START_MINUTE // 60, END_MINUTE // 60 + 1, 2)
        axis.set_yticks(tick_hours, [f"{hour:02d}:00" for hour in tick_hours])
        axis.set_ylim(START_MINUTE / 60, END_MINUTE / 60)

    axes[-1].set_xlabel("Date (UTC)")
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    figure.suptitle("QWIP pass/fail by date and time (06:00-16:00 UTC)")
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
        default=ROOT / "results" / "plots" / "qwip_ratio_heatmap.png",
        help="output plot path",
    )
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    measurements = pd.read_csv(args.input, low_memory=False)
    output_path = plot_qwip_ratio(measurements, args.output)
    print(f"Saved QWIP ratio heatmap to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())