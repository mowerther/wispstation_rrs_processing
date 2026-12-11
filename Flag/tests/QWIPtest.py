"""Calculate QWIP from raw Lu/Ed in one local L1 NetCDF file.

This uses uncorrected Lu/Ed, not the 3C-corrected Rrs used by the main workflow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from ...src.wispstation_rrs.io.datalakes import read_datalakes_file
from ...src.wispstation_rrs.io.wispcloud import read_wispcloud_file
from ...src.wispstation_rrs.qc.qwip import qwip


def assess_file(path: str | Path) -> pd.DataFrame:
    """Read one L1 NetCDF file and calculate QWIP from its Lu/Ed spectra."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such NetCDF file: {path}")

    with Dataset(path, "r") as dataset:
        names = set(dataset.variables)

    if "rsr" in names or any(name.endswith("_qc") for name in names):
        data = read_wispcloud_file(path)
    else:
        data = read_datalakes_file(path)

    with np.errstate(divide="ignore", invalid="ignore"):
        rrs = np.divide(
            data["lu"],
            data["ed"],
            out=np.full_like(data["lu"], np.nan, dtype=float),
            where=np.isfinite(data["ed"]) & (data["ed"] != 0),
        )
    result = qwip(data["wavelength"], rrs)
    result.insert(0, "time_utc", pd.to_datetime(data["time"], unit="s", utc=True))
    result.insert(0, "measurement", np.arange(1, len(result) + 1))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calculate QWIP from raw Lu/Ed in one L1 NetCDF file."
    )
    parser.add_argument("file", type=Path, help="Path to a local L1 NetCDF file")
    parser.add_argument("--csv", type=Path, help="Optional path for saving per-measurement results")
    args = parser.parse_args()

    result = assess_file(args.file)
    passed = int(result["qwip_ok"].sum())
    print(f"File: {args.file}")
    print(f"Measurements passing QWIP: {passed}/{len(result)}")
    print(result.to_string(index=False))

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.csv, index=False)
        print(f"Results saved to: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
