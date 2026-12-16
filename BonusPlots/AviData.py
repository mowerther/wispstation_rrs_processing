"""Plot available measurement values from the final measurements CSV.

Run from the repository root with:
    python BonusPlots/AviData.py --input results/insitu_measurements.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]
_START_MINUTE = 6 * 60
_END_MINUTE = 16 * 60
_PIXEL_INTERVAL_MINUTES = 15
_STATUS_COLORS = ("white", "green", "red", "purple", "yellow")
_STATUS_LABELS = (
    "Measurement unavailable",
    "Illumination and QWIP pass",
    "Illumination and QWIP fail",
    "QWIP fails, illumination passes",
    "Illumination fails, QWIP passes",
)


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


def _availability_grid(measurements: pd.DataFrame) -> pd.DataFrame:
    """Return per-station quality statuses on a 15-minute date/time grid."""
    if measurements.empty:
        raise ValueError("Measurements table contains no rows.")
    if "station" not in measurements.columns:
        raise ValueError("Measurements table is missing required column: station")
    if measurements["station"].isna().any():
        raise ValueError("Column 'station' must not contain missing values.")

    required_flags = {"illumination_ok", "qwip_ok"}
    missing_flags = required_flags.difference(measurements.columns)
    if missing_flags:
        raise ValueError(
            f"Measurements table is missing required columns: {', '.join(sorted(missing_flags))}"
        )

    time_column = next(
        (column for column in ("time_utc", "time_local") if column in measurements.columns),
        None,
    )
    if time_column is None:
        raise ValueError("Measurements table must contain time_local or time_utc.")

    timestamps = pd.to_datetime(measurements[time_column], errors="coerce", utc=True)
    if timestamps.isna().any():
        raise ValueError(f"Column '{time_column}' contains missing or invalid timestamps.")
    timestamps = timestamps.dt.tz_convert(None)

    illumination_ok = _as_bool(measurements["illumination_ok"], "illumination_ok")
    qwip_ok = _as_bool(measurements["qwip_ok"], "qwip_ok")
    status = pd.Series(0, index=measurements.index, dtype="int8")
    status.loc[illumination_ok & qwip_ok] = 1
    status.loc[~illumination_ok & ~qwip_ok] = 2
    status.loc[illumination_ok & ~qwip_ok] = 3
    status.loc[~illumination_ok & qwip_ok] = 4
    minutes = timestamps.dt.hour * 60 + timestamps.dt.minute
    data = pd.DataFrame({
        "station": measurements["station"].astype("string"),
        "date": timestamps.dt.normalize(),
        "minute": minutes,
        "status": status,
    })
    daytime = data[data["minute"].between(_START_MINUTE, _END_MINUTE, inclusive="left")].copy()
    daytime["minute"] = (
        (daytime["minute"] - _START_MINUTE) // _PIXEL_INTERVAL_MINUTES
    ) * _PIXEL_INTERVAL_MINUTES + _START_MINUTE
    summary = daytime.groupby(["station", "date", "minute"], as_index=False, sort=True).agg(
        status=("status", "first")
    )
    all_dates = pd.date_range(data["date"].min(), data["date"].max(), freq="D")
    stations = sorted(data["station"].unique())
    minutes = range(_START_MINUTE, _END_MINUTE, _PIXEL_INTERVAL_MINUTES)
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


def plot_measurement_status_heatmap(measurements: pd.DataFrame, output_path: Path) -> Path:
    """Save a date/time heatmap of measurement availability and quality flags."""
    grid = _availability_grid(measurements)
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
                index=range(_START_MINUTE, _END_MINUTE, _PIXEL_INTERVAL_MINUTES),
                columns=dates,
                fill_value=0,
            )
        )
        image = axis.imshow(
            station_grid.to_numpy(),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(date_start, date_end, _START_MINUTE / 60, _END_MINUTE / 60),
            cmap=ListedColormap(_STATUS_COLORS),
            norm=BoundaryNorm(
                [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
                len(_STATUS_COLORS),
            ),
        )
        axis.set_ylabel(f"{station}\nUTC time")
        tick_hours = range(_START_MINUTE // 60, _END_MINUTE // 60 + 1, 2)
        axis.set_yticks(tick_hours, [f"{hour:02d}:00" for hour in tick_hours])
        axis.set_ylim(_START_MINUTE / 60, _END_MINUTE / 60)
    axes[-1].set_xlabel("Date")
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    figure.suptitle("Measurement status by date and time (06:00-16:00)")
    colorbar = figure.colorbar(
        image,
        ax=axes.tolist(),
        ticks=range(len(_STATUS_LABELS)),
    )
    colorbar.ax.set_yticklabels(_STATUS_LABELS)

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
        default=ROOT / "results" / "plots" / "measurement_status_heatmap.png",
        help="output plot path",
    )
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    measurements = pd.read_csv(args.input, low_memory=False)
    output_path = plot_measurement_status_heatmap(measurements, args.output)
    print(f"Saved measurement-status heatmap to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())