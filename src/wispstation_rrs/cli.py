"""Command line: ``wisp-rrs process``, ``edmax``, ``meteo``, ``overpasses`` and ``plot``."""
from __future__ import annotations

import argparse
import sys
import warnings

from . import __version__
from .settings import Settings

# Errors that follow from a wrong input. They are reported in one line; --debug shows the traceback.
_INPUT_ERRORS = (ValueError, KeyError, OSError, RuntimeError)


def _station_arguments(p) -> None:
    p.add_argument("--station", help="station code for all files (default: from the file names)")
    g = p.add_argument_group("new station", "with --station CODE, for a station that is not in the station table")
    g.add_argument("--lat", type=float, help="latitude in degrees north")
    g.add_argument("--lon", type=float, help="longitude in degrees east")
    g.add_argument("--altitude", type=float, help="altitude of the lake surface in m (default 0)")
    g.add_argument("--timezone", help="local time zone, for example Europe/Zurich (default UTC)")
    g.add_argument("--tiles", nargs="+", help="Sentinel-2 tiles that cover the station, for example T32TMT "
                                              "(default: every product is paired)")


def _station(a, parser):
    """The --station code, or a new station built from --lat, --lon and the options that describe it."""
    described = [name for name in ("altitude", "timezone", "tiles") if getattr(a, name) is not None]
    if a.lat is None and a.lon is None:
        if described:
            parser.error(f"--{described[0]} describes a new station and needs --station, --lat and --lon")
        return a.station
    if a.station is None or a.lat is None or a.lon is None:
        parser.error("a new station needs --station, --lat and --lon")
    from .stations import custom_station

    return custom_station(a.station, a.lat, a.lon, 0.0 if a.altitude is None else a.altitude,
                          timezone=a.timezone or "UTC", tiles=a.tiles or ())


def _l1(a):
    return a.l1 if len(a.l1) > 1 else a.l1[0]


def _process_parser(sub, d: Settings):
    p = sub.add_parser("process", help="compute Rrs and quality criteria from a folder of L1 files")
    p.add_argument("l1", nargs="+", help="L1 folder(s) or file(s)")
    p.add_argument("-o", "--out", default="wisp_rrs_output", help="output folder (default: %(default)s)")
    p.add_argument("--threec", choices=["jax", "o25"], default=d.threec,
                   help="3C implementation: jax (Werther, paper processing) or o25 (Pitarch 2026), default %(default)s")
    _station_arguments(p)
    g = p.add_argument_group("matchup window")
    g.add_argument("--products", nargs="+",
                   help="Sentinel-2 or Sentinel-3 product names: a text file, a folder or names. "
                        "Give the L1 path before this option")
    g.add_argument("--times", help="CSV file of overpass times (time_utc, optional platform, label and station)")
    g.add_argument("--window", type=float, default=d.window_min, help="matchup window in minutes (default %(default)g)")
    g.add_argument("--illum-window", type=float, default=d.illum_window_min,
                   help="window of the illumination MAPE in minutes (default %(default)g)")
    g.add_argument("--context", type=float, default=d.context_min,
                   help="measurements within this many minutes of an overpass are listed in the pairs table "
                        "(default %(default)g)")
    g.add_argument("--fit", choices=["all", "window"], default=d.fit,
                   help="fit all measurements or only those in a matchup window (default %(default)s)")
    g = p.add_argument_group("meteorological inputs")
    g.add_argument("--meteo", help="CSV file with time_utc, station, rh_percent, pressure_hpa, water_temperature_c")
    g.add_argument("--rh", type=float, default=d.rh,
                   help="relative humidity without a meteo row, %% (default %(default)g)")
    g.add_argument("--water-temp", type=float, default=d.water_temp,
                   help="water temperature without a meteo row, degC (default %(default)g)")
    g.add_argument("--pressure", type=float, default=d.pressure,
                   help="air pressure without a meteo row, hPa (default: from the station altitude)")
    g = p.add_argument_group("quality criteria")
    g.add_argument("--mape-max", type=float, default=d.mape_max,
                   help="limit of the Ed(560) MAPE, %% (default %(default)g)")
    g.add_argument("--edmax", help="CSV file of EdMax per date (station, date_local, ed_max)")
    g.add_argument("--fixed-edmax-window", action="store_true",
                   help="pool EdMax over 15 days each side of every date, as the paper processing")
    g.add_argument("--qwip-max", type=float, default=d.qwip_max,
                   help="limit of the absolute QWIP score (default %(default)g)")
    g.add_argument("--sza-max", type=float, default=d.sza_max,
                   help="limit of the solar zenith angle in degrees (default: none)")
    g = p.add_argument_group("bands")
    g.add_argument("--sensors", nargs="+", help="sensors of the band Rrs (default: S2A S2B S2C S3A S3B)")
    g.add_argument("--min-coverage", type=float, default=d.min_coverage,
                   help="minimum share of a band response covered by the spectrum (default %(default)g)")
    g = p.add_argument_group("run")
    g.add_argument("--workers", type=int, default=d.workers,
                   help="worker processes of the 3C fits (default %(default)d)")
    g.add_argument("--no-resume", action="store_true", help="fit again instead of using the results of earlier runs")
    g.add_argument("--no-plots", action="store_true", help="write no plots")
    g.add_argument("--quiet", action="store_true", help="no progress bar")
    return p


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wisp-rrs", description="Rrs and quality criteria from WISPstation L1 files.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--debug", action="store_true", help="show the traceback of an error (before the command)")
    sub = parser.add_subparsers(dest="command", required=True)
    _process_parser(sub, Settings())

    p = sub.add_parser("edmax", help="write the EdMax table of a folder of L1 files, without any 3C fit")
    p.add_argument("l1", nargs="+", help="L1 folder(s) or file(s): the dates of interest and the 30 days before them")
    p.add_argument("-o", "--out", default="edmax.csv", help="CSV file to write (default: %(default)s)")
    p.add_argument("--fixed-edmax-window", action="store_true",
                   help="pool EdMax over 15 days each side of every date, as the paper processing")
    p.add_argument("--quiet", action="store_true", help="no progress bar")
    _station_arguments(p)

    p = sub.add_parser("meteo", help="download relative humidity and air pressure for the days of L1 files")
    p.add_argument("l1", nargs="+", help="L1 folder(s) or file(s)")
    p.add_argument("-o", "--out", default="meteo.csv", help="CSV file to write (default: %(default)s)")
    p.add_argument("--source", choices=["alplakes", "open-meteo"], default="alplakes",
                   help="alplakes: MeteoSwiss COSMO and ICON from an Alplakes server that serves them (the source of "
                        "the paper). open-meteo: public reanalysis for any station. Default %(default)s")
    p.add_argument("--api-url", help="address of the Alplakes server (default: the variable ALPLAKES_API_URL, then "
                                     "the public server, which does not serve the MeteoSwiss data)")
    p.add_argument("--quiet", action="store_true", help="no progress bar")
    _station_arguments(p)

    p = sub.add_parser("overpasses", help="list the overpass times of product names or a times CSV")
    p.add_argument("products", nargs="*", help="product names, a text file or a folder")
    p.add_argument("--times", help="CSV file of overpass times")
    p.add_argument("-o", "--out", help="write the table to this CSV file")

    p = sub.add_parser("plot", help="make the plots of an output folder again")
    p.add_argument("out", help="output folder of wisp-rrs process")
    return parser


def _run_process(a, parser) -> int:
    from .batch import process

    station = _station(a, parser)
    s = Settings(threec=a.threec, window_min=a.window, illum_window_min=a.illum_window, context_min=a.context,
                 rh=a.rh, water_temp=a.water_temp, pressure=a.pressure,
                 sensors=tuple(a.sensors) if a.sensors else None, min_coverage=a.min_coverage,
                 qwip_max=a.qwip_max, mape_max=a.mape_max, sza_max=a.sza_max, fit=a.fit, workers=a.workers,
                 resume=not a.no_resume, plots=not a.no_plots, progress=not a.quiet,
                 fixed_edmax_window=a.fixed_edmax_window)
    tables = process(_l1(a), a.out, s, products=a.products, times=a.times, meteo=a.meteo, edmax=a.edmax,
                     station=station)
    m = tables["measurements"]
    print(f"{len(m)} measurements, {int(m['threec_ok'].sum())} with 3C Rrs, {int(m['insitu_usable'].sum())} usable")
    if len(tables["summary"]):
        o = tables["summary"]
        print(f"{len(o)} overpasses with measurements, {int(o['matchup_usable'].sum())} with a usable measurement")
    print(f"Output: {a.out}")
    return 0


def _run_edmax(a, parser) -> int:
    from .batch import edmax_table
    from .qc import IlluminationSettings
    from .table import write_csv

    settings = IlluminationSettings(extend_before=not a.fixed_edmax_window)
    table = edmax_table(_l1(a), station=_station(a, parser), settings=settings, progress=not a.quiet)
    write_csv(table, a.out)
    with_value = int(table["ed_max"].notna().sum())
    print(f"{len(table)} dates of {table['station'].nunique()} stations, {with_value} with EdMax")
    print(f"Output: {a.out}")
    return 0


def _run_meteo(a, parser) -> int:
    from .io.meteo_download import meteo_table, write_meteo_csv

    table, notes = meteo_table(_l1(a), station=_station(a, parser), source=a.source, api_url=a.api_url,
                               progress=not a.quiet)
    write_meteo_csv(table, a.out, notes)
    print(f"{len(table)} hourly rows of {table['station'].nunique()} stations from {a.source}")
    print(f"Output: {a.out}")
    return 0


def _run_overpasses(a, parser) -> int:
    from .batch import load_overpasses
    from .table import write_csv

    if not a.products and not a.times:
        parser.error("give product names or --times")
    ov = load_overpasses(a.products, a.times)
    if a.out:
        write_csv(ov, a.out)
    else:
        ov = ov.assign(time_utc=ov["time_utc"].map(lambda t: t.isoformat()))
        print(ov.to_string(index=False))
    return 0


def _run_plot(a, parser) -> int:
    from .plots import plot_folder

    files = plot_folder(a.out)
    print(f"{len(files)} plots in {a.out}/plots")
    return 0


_COMMANDS = {"process": _run_process, "edmax": _run_edmax, "meteo": _run_meteo, "overpasses": _run_overpasses,
             "plot": _run_plot}


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    print(f"wisp-rrs: warning: {message}", file=sys.stderr)


def main(argv=None) -> int:
    parser = _parser()
    a = parser.parse_args(argv)
    with warnings.catch_warnings():
        warnings.showwarning = _show_warning
        try:
            return _COMMANDS[a.command](a, parser)
        except _INPUT_ERRORS as exc:
            if a.debug:
                raise
            # str() of a KeyError puts its message in quotes
            message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            print(f"wisp-rrs: error: {message}", file=sys.stderr)
            return 2


if __name__ == "__main__":
    sys.exit(main())
