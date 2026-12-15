"""Process an L1 NetCDF file with 3C and plot measured Ed(560) against the clear-sky model.

Run from the repository root with:
    python BonusPlots/IrrDay.py examples/l1/L1B_Lake_Greifen_Sprectral_20220618_040005.nc

The plot is saved to ``results/plots/irradiance_day.png`` by default. The clear-sky model and
its 20% tolerance envelope use the same illumination model as the processing pipeline.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wispstation_rrs.batch import Settings, process  # noqa: E402
from wispstation_rrs.geometry import seconds_of_day  # noqa: E402
from wispstation_rrs.qc.illumination import build_sin_curve  # noqa: E402
from wispstation_rrs.stations import custom_station  # noqa: E402

TOLERANCE_PERCENT = 20.0
IRRADIANCE_UNIT = r"[W m$^{-2}$ nm$^{-1}$]"


def _local_clock(values: pd.Series) -> pd.Series:
    """Return local wall-clock timestamps without their timezone offsets."""
    return pd.Series(
        [pd.Timestamp(value).tz_localize(None) for value in values],
        index=values.index,
    )


def plot_irradiance_by_day(
    measurements: pd.DataFrame,
    daily: pd.DataFrame,
    output_path: Path,
    tolerance_percent: float = TOLERANCE_PERCENT,
) -> list[Path]:
    """Plot measured Ed(560) and the pipeline's clear-sky model for each station and date."""
    measurement_columns = {"station", "date_local", "time_local", "ed560", "ed560_model"}
    daily_columns = {"station", "date_local", "ed_max", "sunrise_local", "sunset_local"}
    missing_measurements = measurement_columns.difference(measurements.columns)
    if missing_measurements:
        raise ValueError(
            "Measurements table is missing required columns: "
            + ", ".join(sorted(missing_measurements))
        )
    missing_daily = daily_columns.difference(daily.columns)
    if missing_daily:
        raise ValueError(
            "Daily table is missing required columns: " + ", ".join(sorted(missing_daily))
        )
    if measurements.empty:
        raise ValueError("The processing pipeline returned no measurements.")
    if not np.isfinite(tolerance_percent) or tolerance_percent < 0:
        raise ValueError("Tolerance must be a finite, non-negative percentage.")

    plots: list[Path] = []
    groups = list(measurements.groupby(["station", "date_local"], sort=True))
    for (station, date), day in groups:
        date_key = str(date)
        daily_row = daily[
            daily["station"].astype(str).eq(str(station))
            & daily["date_local"].astype(str).eq(date_key)
        ]
        if daily_row.empty:
            raise ValueError(f"No daily clear-sky model was returned for {station} on {date_key}.")
        model_info = daily_row.iloc[0]
        ed_max = float(model_info["ed_max"])
        if not np.isfinite(ed_max):
            raise ValueError(
                f"No clear-sky EdMax is available for {station} on {date_key}; "
                "the pipeline needs valid measurements near solar noon."
            )
        if pd.isna(model_info["sunrise_local"]) or pd.isna(model_info["sunset_local"]):
            raise ValueError(f"No solar schedule is available for {station} on {date_key}.")

        sunrise = seconds_of_day(pd.Timestamp(model_info["sunrise_local"]))
        sunset = seconds_of_day(pd.Timestamp(model_info["sunset_local"]))
        day_length = sunset - sunrise
        curve_time, curve_ed = build_sin_curve(day_length, ed_max, 8.0, 1.8)
        if curve_time.size == 0:
            raise ValueError(f"Could not build a clear-sky model for {station} on {date_key}.")

        local_time = _local_clock(day["time_local"])
        hours = (
            local_time.dt.hour + local_time.dt.minute / 60 + local_time.dt.second / 3600
        ).to_numpy(dtype=float)
        if not np.isfinite(hours).any():
            raise ValueError(f"No valid local measurement times are available for {station} on {date_key}.")
        measured = pd.to_numeric(day["ed560"], errors="coerce").to_numpy(dtype=float)
        model_at_measurements = pd.to_numeric(day["ed560_model"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(measured) & np.isfinite(model_at_measurements) & (model_at_measurements > 0)
        within_tolerance = valid & (
            np.abs(measured - model_at_measurements)
            <= tolerance_percent / 100.0 * model_at_measurements
        )
        outside_tolerance = valid & ~within_tolerance
        not_evaluated = np.isfinite(measured) & ~valid

        curve_hours = (sunrise + curve_time) / 3600.0
        lower = np.maximum(0.0, (1.0 - tolerance_percent / 100.0) * curve_ed)
        upper = (1.0 + tolerance_percent / 100.0) * curve_ed
        figure = Figure(figsize=(9, 5))
        axes = figure.subplots()
        axes.fill_between(
            curve_hours,
            lower,
            upper,
            color="#f2a7a7",
            alpha=0.35,
            label=f"Model tolerance (+/-{tolerance_percent:g}%)",
        )
        axes.plot(curve_hours, curve_ed, color="#111111", linewidth=1.8, label="Clear-sky model")
        axes.scatter(
            hours[within_tolerance],
            measured[within_tolerance],
            color="#1B8A3A",
            edgecolor="black",
            linewidth=0.35,
            s=30,
            label=f"Measured within +/-{tolerance_percent:g}%",
            zorder=3,
        )
        axes.scatter(
            hours[outside_tolerance],
            measured[outside_tolerance],
            color="#C62828",
            edgecolor="black",
            linewidth=0.35,
            s=30,
            label=f"Measured outside +/-{tolerance_percent:g}%",
            zorder=3,
        )
        if not_evaluated.any():
            axes.scatter(
                hours[not_evaluated],
                measured[not_evaluated],
                color="#888888",
                s=24,
                label="Measured; model unavailable or zero",
                zorder=3,
            )

        axes.set_xlim(max(0, min(float(np.nanmin(hours)), sunrise / 3600.0) - 0.25),
                      min(24, max(float(np.nanmax(hours)), sunset / 3600.0) + 0.25))
        axes.set_ylim(bottom=0)
        axes.set_xlabel("Local time of day [hours]")
        axes.set_ylabel(f"Downwelling irradiance at 560 nm {IRRADIANCE_UNIT}")
        axes.set_title(f"{station} - {date_key}: measured irradiance vs. clear-sky model")
        axes.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        axes.legend()
        figure.tight_layout()

        if len(groups) == 1:
            path = output_path
        else:
            safe_station = re.sub(r"[^A-Za-z0-9._-]+", "_", str(station))
            path = output_path.with_name(
                f"{output_path.stem}_{safe_station}_{date_key}{output_path.suffix}"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=200)
        plots.append(path)
    return plots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="L1 NetCDF file")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "irradiance_day",
        help="directory for the 3C pipeline outputs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "plots" / "irradiance_day.png",
        help="output plot path",
    )
    parser.add_argument("--threec", choices=("jax", "o25"), default="jax", help="3C implementation")
    parser.add_argument("--workers", type=int, default=1, help="number of 3C worker processes")
    parser.add_argument("--station", help="built-in station code or custom station name")
    parser.add_argument("--lat", type=float, help="custom station latitude")
    parser.add_argument("--lon", type=float, help="custom station longitude")
    parser.add_argument("--altitude", type=float, default=0.0, help="custom station altitude in metres")
    parser.add_argument("--timezone", default="UTC", help="custom station time zone")
    args = parser.parse_args(argv)

    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")
    if (args.lat is None) != (args.lon is None):
        parser.error("custom station coordinates require both --lat and --lon")
    if args.lat is not None and args.station is None:
        parser.error("custom station coordinates require --station")

    station = args.station
    if args.lat is not None and args.lon is not None:
        station = custom_station(
            args.station,
            args.lat,
            args.lon,
            args.altitude,
            timezone=args.timezone,
        )

    settings = Settings(
        threec=args.threec,
        workers=args.workers,
        mape_max=TOLERANCE_PERCENT,
        plots=False,
    )
    tables = process(args.input, args.out, settings, station=station)
    output_paths = plot_irradiance_by_day(
        tables["measurements"],
        tables["daily"],
        args.output,
    )
    print(f"Processed {len(tables['measurements'])} measurements with 3C.")
    for path in output_paths:
        print(f"Saved irradiance plot to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())