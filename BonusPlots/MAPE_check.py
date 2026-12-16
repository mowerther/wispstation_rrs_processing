"""Plot Ed, Lu and Rrs spectra for measurements that fail the illumination check.

Run from the repository root with:
    python BonusPlots/MAPE_check.py path/to/measurement.nc
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wispstation_rrs.batch import Settings, process  # noqa: E402
from wispstation_rrs.io import read_l1_file  # noqa: E402
from wispstation_rrs.types import Spectra  # noqa: E402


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


def plot_illumination_failures(
    spectra: Spectra,
    measurements: pd.DataFrame,
    hyperspectral: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    """Write one three-panel spectral plot for every illumination-failed measurement."""
    required = {"station", "time_utc", "illumination_ok", "illum_mape"}
    missing = required.difference(measurements.columns)
    if missing:
        raise ValueError(f"Measurements table is missing required columns: {', '.join(sorted(missing))}")
    if not {"station", "time_utc"}.issubset(hyperspectral.columns):
        raise ValueError("Hyperspectral table must contain station and time_utc columns.")

    measurement_table = measurements[["station", "time_utc", "illumination_ok", "illum_mape"]].copy()
    hyper_table = hyperspectral.copy()
    for table in (measurement_table, hyper_table):
        table["time_utc"] = pd.to_datetime(table["time_utc"], errors="coerce", utc=True)
        if table["time_utc"].isna().any():
            raise ValueError("Column 'time_utc' contains missing or invalid timestamps.")
    measurement_table["illumination_ok"] = _as_bool(
        measurement_table["illumination_ok"],
        "illumination_ok",
    )
    measurement_table["illum_mape"] = pd.to_numeric(
        measurement_table["illum_mape"],
        errors="coerce",
    )
    invalid_mape = measurements["illum_mape"].notna() & measurement_table["illum_mape"].isna()
    if invalid_mape.any():
        raise ValueError("Column 'illum_mape' must contain numeric values or be empty.")

    rrs_columns = [column for column in hyper_table if re.fullmatch(r"rrs_\d+", column)]
    rrs_columns.sort(key=lambda column: int(column.split("_", 1)[1]))
    if not rrs_columns:
        raise ValueError("Hyperspectral table contains no rrs_<wavelength> columns.")

    metadata = spectra.meta[["station", "time_utc"]].copy()
    metadata["time_utc"] = pd.to_datetime(metadata["time_utc"], errors="coerce", utc=True)
    if metadata["time_utc"].isna().any():
        raise ValueError(f"Station {spectra.station} has invalid measurement timestamps.")
    raw_spectra = metadata.assign(
        ed=list(spectra.ed),
        lu=list(spectra.lu),
    )
    matched = raw_spectra.merge(
        measurement_table,
        on=["station", "time_utc"],
        how="inner",
        validate="one_to_one",
    ).merge(
        hyper_table[["station", "time_utc", *rrs_columns]],
        on=["station", "time_utc"],
        how="inner",
        validate="one_to_one",
    )
    if len(matched) != len(raw_spectra):
        raise ValueError(
            "Could not match every raw spectrum to the processed illumination result."
        )
    failed = matched.loc[~matched["illumination_ok"]]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []

    rrs_wavelengths = np.array(
        [int(column.split("_", 1)[1]) for column in rrs_columns],
        dtype=float,
    )
    for _, row in failed.iterrows():
        timestamp = row["time_utc"]
        mape = row["illum_mape"]
        mape_label = f"{mape:.2f}%" if pd.notna(mape) and np.isfinite(mape) else "unavailable"
        figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        axes[0].plot(spectra.wavelength, np.asarray(row["ed"], dtype=float), color="tab:blue")
        axes[0].set_ylabel(r"Ed [W m$^{-2}$ nm$^{-1}$]")
        axes[0].set_title("Downwelling irradiance (Ed)")

        axes[1].plot(spectra.wavelength, np.asarray(row["lu"], dtype=float), color="tab:orange")
        axes[1].set_ylabel(r"Lu [W m$^{-2}$ nm$^{-1}$ sr$^{-1}$]")
        axes[1].set_title("Upwelling radiance (Lu)")

        rrs = pd.to_numeric(row[rrs_columns], errors="coerce").to_numpy(dtype=float)
        axes[2].plot(rrs_wavelengths, rrs, color="tab:green")
        axes[2].set_ylabel(r"Rrs [sr$^{-1}$]")
        axes[2].set_xlabel("Wavelength (nm)")
        axes[2].set_title("Remote-sensing reflectance (Rrs)")
        for axis in axes:
            axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

        figure.suptitle(
            f"{row['station']} - {timestamp:%Y-%m-%d %H:%M:%S} UTC "
            f"(illumination MAPE: {mape_label})"
        )
        figure.tight_layout()
        filename = f"{row['station']}_{timestamp:%Y%m%dT%H%M%S}_illumination_failed.png"
        path = output_dir / filename
        figure.savefig(path, dpi=180)
        plt.close(figure)
        output_paths.append(path)

    return output_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="one L1 NetCDF measurement file")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "plots" / "illumination_failures",
        help="directory for plots of failed measurements",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "results" / "mape_check_processing",
        help="directory for processing tables and reusable 3C fit cache",
    )
    parser.add_argument("--threec", choices=("jax", "o25"), default="jax", help="3C implementation")
    parser.add_argument("--workers", type=int, default=1, help="number of parallel 3C fits")
    parser.add_argument("--station", help="built-in station code for a file with an unknown name")
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    spectra = read_l1_file(args.input, station=args.station)
    tables = process(
        args.input,
        args.work_dir,
        settings=Settings(threec=args.threec, workers=args.workers, plots=False),
        station=args.station,
    )
    output_paths = plot_illumination_failures(
        spectra,
        tables["measurements"],
        tables["hyperspectral"],
        args.output_dir,
    )
    if output_paths:
        for path in output_paths:
            print(f"Saved illumination-failure plot to {path}")
    else:
        print("No measurements failed the illumination check; no plots were created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())