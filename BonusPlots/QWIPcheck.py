"""Plot Rrs spectra colored by their processed QWIP score.

Run from the repository root with:
    python BonusPlots/QWIPcheck.py path/to/netcdf_folder

QWIP is calculated from 3C-derived Rrs, so each score is joined to its Rrs
spectrum using the station and measurement timestamp.
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wispstation_rrs.batch import Settings, process  # noqa: E402
from wispstation_rrs.io import list_l1_files  # noqa: E402


_SCORE_CLASSES = (
    ("green", "|QWIP| < 0.2"),
    ("orange", "0.2 <= |QWIP| <= 0.3"),
    ("red", "|QWIP| > 0.3"),
)


def _score_color(score: float) -> str:
    """Return a color class based on the magnitude of one finite QWIP score."""
    if not np.isfinite(score):
        raise ValueError(f"QWIP score must be finite; got {score!r}.")
    score = abs(score)
    if score < 0.2:
        return "green"
    if score <= 0.3:
        return "orange"
    return "red"


def _match_rrs_scores(
    hyperspectral: pd.DataFrame,
    measurements: pd.DataFrame,
    rrs_columns: list[str],
) -> pd.DataFrame:
    """Join QWIP scores to their Rrs spectra by station and UTC measurement time."""
    required = {"station", "time_utc", "qwip_score"}
    missing = required.difference(measurements.columns)
    if missing:
        raise ValueError(f"Measurements table is missing required columns: {', '.join(sorted(missing))}")
    missing = {"station", "time_utc"}.difference(hyperspectral.columns)
    if missing:
        raise ValueError(f"Hyperspectral table is missing required columns: {', '.join(sorted(missing))}")
    if measurements.empty:
        raise ValueError("The processing pipeline returned no measurements.")
    if hyperspectral.empty:
        raise ValueError("The processing pipeline returned no Rrs spectra.")

    scores = measurements[["station", "time_utc", "qwip_score"]].copy()
    scores["time_utc"] = pd.to_datetime(scores["time_utc"], errors="coerce", utc=True)
    if scores["time_utc"].isna().any():
        raise ValueError("Column 'time_utc' contains missing or invalid timestamps.")
    scores["qwip_score"] = pd.to_numeric(scores["qwip_score"], errors="coerce")
    invalid_scores = measurements["qwip_score"].notna() & scores["qwip_score"].isna()
    if invalid_scores.any():
        raise ValueError("Column 'qwip_score' must contain numeric values or be empty.")

    spectra = hyperspectral[["station", "time_utc", *rrs_columns]].copy()
    spectra["time_utc"] = pd.to_datetime(spectra["time_utc"], errors="coerce", utc=True)
    if spectra["time_utc"].isna().any():
        raise ValueError("Hyperspectral column 'time_utc' contains missing or invalid timestamps.")
    matched = spectra.merge(
        scores,
        on=["station", "time_utc"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = matched["_merge"] != "both"
    if unmatched.any():
        raise ValueError(
            f"Could not match QWIP scores to {int(unmatched.sum())} Rrs spectra."
        )
    if len(matched) != len(scores):
        raise ValueError(
            "The number of QWIP scores does not match the number of Rrs spectra."
        )
    return matched.drop(columns="_merge")


def plot_rrs_spectra(
    hyperspectral: pd.DataFrame,
    measurements: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot each Rrs spectrum, colored by the QWIP score from the same measurement."""
    rrs_columns = [column for column in hyperspectral if re.fullmatch(r"rrs_\d+", column)]
    rrs_columns.sort(key=lambda column: int(column.split("_", 1)[1]))
    if not rrs_columns:
        raise ValueError("Hyperspectral table contains no rrs_<wavelength> columns.")

    matched = _match_rrs_scores(hyperspectral, measurements, rrs_columns)
    wavelengths = np.array([int(column.split("_", 1)[1]) for column in rrs_columns], dtype=float)
    figure, axes = plt.subplots(figsize=(12, 7))
    plotted_lines = 0
    missing_scores = 0
    missing_spectra = 0
    for _, row in matched.iterrows():
        score = row["qwip_score"]
        if pd.isna(score) or not np.isfinite(score):
            missing_scores += 1
            continue
        rrs = pd.to_numeric(row[rrs_columns], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(rrs).any():
            missing_spectra += 1
            continue
        axes.plot(
            wavelengths,
            rrs,
            color=_score_color(float(score)),
            alpha=0.65,
            linewidth=0.8,
        )
        plotted_lines += 1

    if plotted_lines == 0:
        plt.close(figure)
        raise ValueError("No Rrs spectra with finite QWIP scores could be plotted.")
    if missing_scores:
        warnings.warn(f"Skipped {missing_scores} measurements without a finite QWIP score.")
    if missing_spectra:
        warnings.warn(f"Skipped {missing_spectra} measurements without finite Rrs values.")

    legend = [
        Line2D([], [], color=color, linewidth=2, label=label)
        for color, label in _SCORE_CLASSES
    ]
    axes.legend(handles=legend, title="QWIP score")
    axes.set_xlabel("Wavelength (nm)")
    axes.set_ylabel(r"Remote-sensing reflectance, Rrs [sr$^{-1}$]")
    axes.set_title("Rrs spectra grouped by their QWIP score")
    axes.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_folder", type=Path, help="folder of L1 NetCDF files (searched recursively)")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "plots" / "rrs_spectra_by_qwip.png",
        help="output plot path",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "results" / "qwip_srf_processing",
        help="directory for 3C/QWIP pipeline tables and reusable fit cache",
    )
    parser.add_argument("--threec", choices=("jax", "o25"), default="jax", help="3C implementation")
    parser.add_argument("--workers", type=int, default=1, help="number of parallel 3C fits")
    parser.add_argument("--station", help="built-in station code for files with unknown names")
    args = parser.parse_args(argv)
    if not args.input_folder.is_dir():
        parser.error(f"input folder not found: {args.input_folder}")

    files = list_l1_files(args.input_folder)
    if not files:
        parser.error(f"no NetCDF files found in: {args.input_folder}")

    tables = process(
        files,
        args.work_dir,
        settings=Settings(threec=args.threec, workers=args.workers, plots=False),
        station=args.station,
    )
    output_path = plot_rrs_spectra(tables["hyperspectral"], tables["measurements"], args.output)
    print(f"Saved QWIP-colored Rrs plot to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())