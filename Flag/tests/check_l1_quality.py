"""Assess the L1 quality flags in exactly one NetCDF file."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from wispstation_rrs.io import read_l1_file
from wispstation_rrs.qc import l1_flags


ROOT = Path(__file__).resolve().parent
DEFAULT_FILE = ROOT / "examples" / "l1" / "WISPstation012_20250710_L1_SPEC.nc"


def assess_l1_file(
    path: str | Path,
    wl_min: float = 350.0,
    wl_max: float = 900.0,
    sza_max: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one L1 file and return its spectra and per-measurement quality flags."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such L1 file: {path}")

    spectra = read_l1_file(path)
    flags = l1_flags(
        spectra,
        wl_min=wl_min,
        wl_max=wl_max,
        sza_max=sza_max,
    )
    return spectra.meta, flags


def print_summary(path: Path, meta: pd.DataFrame, flags: pd.DataFrame) -> None:
    print(f"File: {path}")
    print(f"Measurements: {len(meta)}")
    for name in ("qual_ok", "spectra_finite", "spectra_positive", "sza_ok", "l1_ok"):
        count = int(flags[name].sum())
        print(f"{name}: {count}/{len(flags)} pass")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Assess L1 quality flags in one NetCDF file."
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=DEFAULT_FILE,
        help=f"L1 NetCDF file (default: {DEFAULT_FILE})",
    )
    parser.add_argument("--wl-min", type=float, default=350.0)
    parser.add_argument("--wl-max", type=float, default=900.0)
    parser.add_argument(
        "--sza-max",
        type=float,
        default=None,
        help="Maximum allowed solar zenith angle in degrees",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional output CSV path")
    args = parser.parse_args()

    meta, flags = assess_l1_file(
        args.file,
        wl_min=args.wl_min,
        wl_max=args.wl_max,
        sza_max=args.sza_max,
    )
    print_summary(args.file, meta, flags)

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        result = meta.copy()
        for name in flags.columns:
            if name != "time_utc":
                result[name] = flags[name]
        result.to_csv(args.csv, index=False)
        print(f"Quality table: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
