"""Run 3C, QWIP, and illumination processing on local L1 NetCDF files.

Examples:
    python BonusPlots/wisp_flag.py examples/genf26/L1_Lexplore_Sprectral_20260322_111506.nc --out results/genf26
    python BonusPlots/wisp_flag.py path/to/file.nc --station ABC --lat 47.37 --lon 8.66
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wispstation_rrs.batch import Settings, process  # noqa: E402
from wispstation_rrs.stations import custom_station  # noqa: E402


def plot_rrs_by_time(hyperspectral: pd.DataFrame, measurements: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Save a wavelength-by-time heatmap of 3C Rrs for each station."""
    def cell_edges(centres: np.ndarray) -> np.ndarray:
        if centres.size == 1:
            return np.array([centres[0] - 0.5, centres[0] + 0.5])
        midpoints = (centres[:-1] + centres[1:]) / 2
        return np.concatenate((
            [centres[0] - (midpoints[0] - centres[0])],
            midpoints,
            [centres[-1] + (centres[-1] - midpoints[-1])],
        ))

    rrs_columns = [c for c in hyperspectral.columns if re.fullmatch(r"rrs_\d+", c)]
    rrs_columns.sort(key=lambda c: int(c.split("_", 1)[1]))
    if not rrs_columns:
        raise ValueError("No hyperspectral Rrs columns are available to plot")

    flags = measurements[["station", "time_utc", "qwip_ok", "illumination_ok"]]
    plotted = hyperspectral.merge(flags, on=["station", "time_utc"], how="left", validate="one_to_one")
    wavelengths = np.array([int(c.split("_", 1)[1]) for c in rrs_columns], dtype=float)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []

    for station, group in plotted.groupby("station", sort=True):
        group = group.sort_values("time_utc", kind="stable").reset_index(drop=True)
        times = pd.to_datetime(group["time_utc"], utc=True)
        y = mdates.date2num(times.dt.to_pydatetime())
        rrs = group[rrs_columns].to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(12, max(4, min(12, len(group) * 0.18))))
        mesh = ax.pcolormesh(cell_edges(wavelengths), cell_edges(y), rrs, shading="flat", cmap="viridis")

        qwip_failed = ~group["qwip_ok"].fillna(False).astype(bool).to_numpy()
        mape_failed = ~group["illumination_ok"].fillna(False).astype(bool).to_numpy()
        q_x = wavelengths[0] - 15
        m_x = wavelengths[0] - 7
        if qwip_failed.any():
            ax.scatter(np.full(qwip_failed.sum(), q_x), y[qwip_failed], marker="o", s=32,
                       facecolor="white", edgecolor="black", linewidth=0.7, zorder=3,
                       label="QWIP failed")
        if mape_failed.any():
            ax.scatter(np.full(mape_failed.sum(), m_x), y[mape_failed], marker="s", s=32,
                       facecolor="black", edgecolor="white", linewidth=0.7, zorder=3,
                       label="Illumination MAPE failed")

        ax.set_xlim(wavelengths[0] - 22, wavelengths[-1])
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Measurement time (UTC)")
        ax.set_title(f"3C Rrs by time - {station}")
        locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
        ax.yaxis_date()
        ax.yaxis.set_major_locator(locator)
        ax.yaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        fig.colorbar(mesh, ax=ax, label="3C Rrs (sr$^{-1}$)")
        if qwip_failed.any() or mape_failed.any():
            ax.legend(loc="best")
        fig.tight_layout()

        safe_station = re.sub(r"[^A-Za-z0-9._-]+", "_", str(station))
        path = output_dir / f"rrs_time_wavelength_{safe_station}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        files.append(path)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Process local WISPstation L1 NetCDF files with 3C, QWIP, and illumination."
    )
    parser.add_argument("files", nargs="+", type=Path, help="Local L1 NetCDF file(s)")
    parser.add_argument("--out", type=Path, default=Path("local_l1_output"), help="Output folder") # definition output folder
    parser.add_argument("--threec", choices=("jax", "o25"), default="jax", help="3C implementation") # choice of 3C implementation
    parser.add_argument("--station", help="Built-in station code or code for a custom station")
    parser.add_argument("--lat", type=float, help="Custom station latitude")
    parser.add_argument("--lon", type=float, help="Custom station longitude")
    parser.add_argument("--altitude", type=float, default=0.0, help="Custom station altitude in metres")
    parser.add_argument("--timezone", default="UTC", help="Custom station timezone")
    parser.add_argument("--tiles", nargs="*", default=(), help="Custom station Sentinel-2 tiles")
    parser.add_argument("--vza", type=float, default=45.0, help="Custom station view zenith angle")
    parser.add_argument("--raa", type=float, default=135.0, help="Custom station relative azimuth")
    parser.add_argument("--products", nargs="+", help="Overpass product name(s), text file, or folder")
    parser.add_argument("--times", type=Path, help="CSV of overpass times") # overpass times in CSV format
    parser.add_argument("--meteo", type=Path, help="Optional meteorology CSV")
    parser.add_argument("--edmax", type=Path, help="Optional EdMax CSV")
    parser.add_argument("--threec-fit", choices=("all", "window"), default="all",
                        help="Fit all measurements or only measurements near overpasses")
    parser.add_argument("--workers", type=int, default=2, help="3C worker processes")
    parser.add_argument("--rh", type=float, default=60.0, help="Default relative humidity in percent")
    parser.add_argument("--water-temp", type=float, default=20.0, help="Default water temperature in Celsius")
    parser.add_argument("--pressure", type=float, help="Default pressure in hPa; otherwise from station altitude")
    parser.add_argument("--qwip-max", type=float, default=0.2, help="Maximum absolute QWIP score")
    parser.add_argument("--mape-max", type=float, default=20.0, help="Maximum illumination MAPE in percent")
    parser.add_argument("--no-plots", action="store_true", help="Do not write diagnostic or Rrs plots")
    parser.add_argument("--no-resume", action="store_true", help="Do not reuse cached 3C fits")
    args = parser.parse_args(argv)

    missing = [str(path) for path in args.files if not path.is_file()]
    if missing:
        parser.error("input file(s) not found: " + ", ".join(missing))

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
            view_zenith_deg=args.vza,
            relative_azimuth_deg=args.raa,
            tiles=args.tiles,
        )

    settings = Settings(
        threec=args.threec,
        fit=args.threec_fit,
        workers=args.workers,
        rh=args.rh,
        water_temp=args.water_temp,
        pressure=args.pressure,
        qwip_max=args.qwip_max,
        mape_max=args.mape_max,
        plots=not args.no_plots,
        resume=not args.no_resume,
    )
    tables = process(
        args.files,
        args.out,
        settings,
        products=args.products,
        times=args.times,
        meteo=args.meteo,
        edmax=args.edmax,
        station=station,
    )

    measurements = tables["measurements"]
    print(f"Measurements: {len(measurements)}")
    print(f"3C fits: {int(measurements['threec_fitted'].sum())}")
    print(f"QWIP pass: {int(measurements['qwip_ok'].sum())}/{len(measurements)}")
    print(f"Illumination pass: {int(measurements['illumination_ok'].sum())}/{len(measurements)}")
    columns = [
        "station", "time_utc", "threec_ok", "qwip_score", "qwip_ok",
        "illum_mape", "illumination_ok",
    ]
    print(measurements[columns].to_string(index=False))

    if len(tables["summary"]):
        overpasses = tables["summary"]
        print("\nOverpass illumination MAPE:")
        print(overpasses[["station", "overpass_time_utc", "illum_mape_window", "illum_decision"]]
              .to_string(index=False))
    if not args.no_plots:
        plots = plot_rrs_by_time(tables["hyperspectral"], measurements, args.out / "plots")
        print("\nRrs heatmap(s):")
        for path in plots:
            print(path)
    print(f"\nFull tables and run settings: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
