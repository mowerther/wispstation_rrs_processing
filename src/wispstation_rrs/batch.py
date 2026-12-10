"""Batch processing of WISPstation L1 files to quality-filtered Rrs.

:func:`process` reads every L1 file of a folder, fits the 3C model to each measurement in a pool
of worker processes (with a progress bar), computes QWIP, the illumination criterion and the
band Rrs of the satellite sensors, pairs the measurements with the satellite overpasses and
writes the output tables, the run settings and the plots. :func:`edmax_table` computes the EdMax
of the illumination criterion from L1 files without any 3C fit.

The 3C results of each station and day are kept in ``<out>/cache/<threec>``. A second run with the
same inputs and 3C settings takes them from there, so an interrupted run continues with the fits
that were not finished.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import warnings
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .geometry import solar_angles
from .io import meteo_for, read_l1_folder, read_meteo_csv
from .overpass import (is_product_name, overpasses_for_station, pair, read_products, read_times_csv,
                       unique_overpasses)
from .qc import IlluminationSettings, l1_flags, qwip, read_edmax_csv
from .qc.illumination import daily_metrics, ed_series, edmax_by_date, mape_centred, mape_window, modelled_ed
from .settings import Settings
from .srf import available_sensors, load_srf, resample
from .table import (ILLUMINATION_CHECK, MEASUREMENT_CHECKS, RUN_SETTINGS, TABLES, add_usable, band_columns,
                    platform_bands, write_csv)
from .threec import MODEL_GRID, available_models, fit_one, init_worker
from .types import Spectra, ThreeCResult

__all__ = ["Settings", "TABLES", "edmax_table", "load_overpasses", "process", "process_station", "run_fits"]

# Part of the key of every cached fit. A change discards the caches of earlier runs, so it is
# raised only when the fits themselves change, not with every release of the package.
CACHE_VERSION = "0.1.0"
# libraries whose versions are written to the run settings
_LIBRARIES = ("numpy", "scipy", "pandas", "pvlib", "lmfit", "jax", "jaxlib")


def load_overpasses(products=None, times=None) -> pd.DataFrame:
    """One row per acquisition from product names (file, folder or list) and a times CSV."""
    if products is None:
        sources = []
    elif isinstance(products, (list, tuple)):
        sources = list(products)
    else:
        sources = [products]
    items = []
    for source in sources:
        path = Path(str(source))
        if path.is_file() or path.is_dir():
            items += read_products(path)
        elif is_product_name(str(source)):
            items += read_products([str(source)])
        else:
            raise FileNotFoundError(
                f"No such file or folder, and not a Sentinel-2 or Sentinel-3 product name: {source}")
    if times is not None:
        items += read_times_csv(times)
    return unique_overpasses(items)


# 3C fits ------------------------------------------------------------------------------------------

def _task_key(model: str, options: dict, args: dict) -> str:
    h = hashlib.sha1()
    h.update(json.dumps([model, options, CACHE_VERSION], sort_keys=True, default=str).encode())
    for name in ("wavelength", "ed", "ls", "lu"):
        h.update(np.ascontiguousarray(args[name], dtype=float).tobytes())
    h.update(json.dumps([args[k] for k in ("sza", "vza", "raa", "rh", "pressure", "water_temp")]).encode())
    return h.hexdigest()


def _save_cache(path: Path, keys: list, results: list) -> None:
    names = list(dict.fromkeys(k for r in results for k in r.params))  # parameter order of the model
    params = np.array([[r.params.get(k, np.nan) for k in names] for r in results], dtype=float)
    params = params.reshape(len(results), len(names))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, keys=np.array(keys), wavelength=results[0].wavelength,
        rrs=np.array([r.rrs for r in results]), rrs_model=np.array([r.rrs_model for r in results]),
        rrs_surface=np.array([r.rrs_surface for r in results]), cost=np.array([r.cost for r in results]),
        success=np.array([r.success for r in results]), nfev=np.array([r.nfev for r in results]),
        message=np.array([r.message for r in results]), param_names=np.array(names, dtype=str), params=params)
    tmp.replace(path)


_CACHE_ARRAYS = ("keys", "wavelength", "rrs", "rrs_model", "rrs_surface", "cost", "success", "nfev", "message",
                 "param_names", "params")


def _load_cache(path: Path) -> dict:
    """{key: ThreeCResult} of a cache file, empty when the file is missing or cannot be read."""
    try:
        with np.load(path, allow_pickle=False) as z:
            # every array is decompressed once, not once per measurement
            a = {name: z[name] for name in _CACHE_ARRAYS}
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return {}
    names = [str(n) for n in a["param_names"]]
    out = {}
    for i, key in enumerate(a["keys"]):
        values = a["params"][i]
        # a fit that raised has no parameters: earlier versions stored it as a row of NaN
        params = {k: float(v) for k, v in zip(names, values)} if np.isfinite(values).any() else {}
        out[str(key)] = ThreeCResult(
            wavelength=a["wavelength"], rrs=a["rrs"][i], rrs_model=a["rrs_model"][i],
            rrs_surface=a["rrs_surface"][i], params=params, cost=float(a["cost"][i]),
            success=bool(a["success"][i]), message=str(a["message"][i]), nfev=int(a["nfev"][i]))
    return out


def _fit_in_pool(pending: list, model: str, options: dict, workers: int, record) -> None:
    """Fit ``pending`` in ``workers`` processes and pass every (task, result) to ``record``."""
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=init_worker,
                             initargs=(model, options)) as ex:
        queue = iter(pending)
        running = {}
        try:
            while True:
                while len(running) < 4 * workers:
                    t = next(queue, None)
                    if t is None:
                        break
                    running[ex.submit(fit_one, t["args"])] = t
                if not running:
                    break
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in done:
                    record(running.pop(fut), fut.result())
        except BrokenProcessPool as exc:
            raise RuntimeError(
                f"A worker process of the 3C fits stopped. Either the 3C model {model!r} could not be built with "
                f"the options {options}, or the system ended the process (for example for lack of memory). "
                "Run with one worker (--workers 1) to see the error of the model.") from exc
        except BaseException:
            # an interrupt: the fits still in the queue are dropped, those running end on their own
            for fut in running:
                fut.cancel()
            raise


def run_fits(tasks: list, settings: Settings, cache_dir: Path | None = None, stats: dict | None = None) -> dict:
    """Fit all tasks; returns {key: ThreeCResult}.

    ``tasks`` are dicts with ``key``, ``day`` (cache group, for example ``GFN_20220618``) and
    ``args`` (keyword arguments of the fit). Fits found in the cache are not repeated. The fits of
    a day are written to the cache when its last fit returns. When the run is interrupted, the
    fits finished so far are written as well. A fit that raised is not kept in the cache, so a
    later run tries it again. ``stats``, when given, receives the number of fits taken from the
    cache (``cached``) and the number left to this run (``fitted``).
    """
    results = {}
    if cache_dir is not None and settings.resume:
        for day in dict.fromkeys(t["day"] for t in tasks):
            cached = _load_cache(cache_dir / f"{day}.npz")
            results.update({key: res for key, res in cached.items() if res.params})
    pending = [t for t in tasks if t["key"] not in results]
    if stats is not None:
        stats.update(cached=len(tasks) - len(pending), fitted=len(pending))
    if not pending:
        return results
    remaining: dict[str, int] = {}
    for t in pending:
        remaining[t["day"]] = remaining.get(t["day"], 0) + 1
    unsaved: dict[str, dict] = {}
    bar = None
    if settings.progress:
        from tqdm.auto import tqdm
        bar = tqdm(total=len(pending), desc=f"3C fits ({settings.threec})", unit="fit", dynamic_ncols=True)

    def save(day):
        new = unsaved.pop(day, {})
        if cache_dir is None:
            return
        path = cache_dir / f"{day}.npz"
        # fits of earlier runs of the day stay in the cache next to the new ones
        kept = _load_cache(path) if path.is_file() else {}
        kept.update(new)
        kept = {key: res for key, res in kept.items() if res.params}
        if kept:
            _save_cache(path, list(kept), list(kept.values()))

    def record(task, result):
        results[task["key"]] = result
        unsaved.setdefault(task["day"], {})[task["key"]] = result
        remaining[task["day"]] -= 1
        if remaining[task["day"]] == 0:
            save(task["day"])
        if bar is not None:
            bar.update(1)

    options = dict(settings.threec_options)
    workers = int(settings.workers)
    try:
        if workers <= 1:
            init_worker(settings.threec, options)
            for t in pending:
                record(t, fit_one(t["args"]))
        else:
            _fit_in_pool(pending, settings.threec, options, workers, record)
    finally:
        # after an interrupt or an error, the days in progress keep the fits finished so far
        for day in list(unsaved):
            try:
                save(day)
            except OSError as exc:
                warnings.warn(f"The 3C results of {day} could not be written to the cache: {exc}")
        if bar is not None:
            bar.close()
    return results


# per station --------------------------------------------------------------------------------------

def _station_with_coordinates(sp: Spectra):
    st = sp.attrs["station_info"]
    if not (np.isfinite(st.lat) and np.isfinite(st.lon)):
        raise ValueError(f"Station {sp.station} has no coordinates: pass station=custom_station(...)")
    return st


def _base_table(sp: Spectra, settings: Settings, meteo_table) -> pd.DataFrame:
    st = _station_with_coordinates(sp)
    meta = sp.meta
    t = pd.DatetimeIndex(meta["time_utc"])
    local = t.tz_convert(st.timezone)
    geo = solar_angles(t, st.lat, st.lon)
    met = meteo_for(sp, meteo_table, rh=settings.rh, water_temp=settings.water_temp, pressure=settings.pressure,
                    tolerance_min=settings.meteo_tolerance_min)
    flags = l1_flags(sp, sza_max=settings.sza_max, sza=geo["sza"].to_numpy())
    base = pd.DataFrame({
        "station": sp.station, "file": meta["file"].to_numpy(), "time_utc": t,
        "time_local": [x.isoformat() for x in local], "date_local": [x.date().isoformat() for x in local],
        "sza": geo["sza"].to_numpy(), "saa": geo["saa"].to_numpy(),
        "vza": float(st.view_zenith_deg), "raa": float(st.relative_azimuth_deg),
        "rh_percent": met["rh_percent"].to_numpy(), "pressure_hpa": met["pressure_hpa"].to_numpy(),
        "water_temperature_c": met["water_temperature_c"].to_numpy(), "meteo_source": met["meteo_source"].to_numpy(),
    })
    for col in ("ed_qual_ok", "ls_qual_ok", "lu_qual_ok"):
        base[col] = meta[col].to_numpy(dtype=bool)
    for col in ("qual_ok", "spectra_finite", "spectra_positive", "sza_ok", "l1_ok"):
        base[col] = flags[col].to_numpy(dtype=bool)
    return base


def _tasks(sp: Spectra, base: pd.DataFrame, fit_mask: np.ndarray, settings: Settings) -> list:
    tasks = []
    for i in np.flatnonzero(fit_mask):
        r = base.iloc[i]
        args = {"wavelength": sp.wavelength, "ed": sp.ed[i], "ls": sp.ls[i], "lu": sp.lu[i],
                "sza": float(r["sza"]), "vza": float(r["vza"]), "raa": float(r["raa"]),
                "rh": float(r["rh_percent"]), "pressure": float(r["pressure_hpa"]),
                "water_temp": float(r["water_temperature_c"])}
        key = _task_key(settings.threec, settings.threec_options, args)
        day = f"{sp.station}_{r['date_local'].replace('-', '')}"
        tasks.append({"key": key, "day": day, "args": args, "index": int(i)})
    return tasks


def _threec_columns(base: pd.DataFrame, tasks: list, results: dict, settings: Settings, not_fitted: np.ndarray):
    n = len(base)
    rrs = np.full((n, MODEL_GRID.size), np.nan)
    # threec_ok is filled after the loop and keeps its place among the columns
    cols = {"threec_model": settings.threec, "threec_fitted": np.zeros(n, dtype=bool), "threec_ok": None,
            "threec_converged": np.zeros(n, dtype=bool), "threec_cost": np.full(n, np.nan),
            "threec_nfev": np.zeros(n, dtype=int), "threec_message": np.array(not_fitted, dtype=object)}
    params = {}
    for t in tasks:
        i, res = t["index"], results[t["key"]]
        rrs[i] = res.rrs
        # a fit that raised (for example an input outside the range of the model) has no parameters
        cols["threec_fitted"][i] = bool(res.params)
        cols["threec_converged"][i] = bool(res.success)
        cols["threec_cost"][i] = res.cost
        cols["threec_nfev"][i] = res.nfev
        cols["threec_message"][i] = res.message
        for k, v in res.params.items():
            params.setdefault(f"p_{k}", np.full(n, np.nan))[i] = v
    cols["threec_ok"] = np.isfinite(rrs).all(axis=1)
    out = pd.DataFrame(cols, index=base.index)
    for k, v in params.items():
        out[k] = v
    return out, rrs


def _illumination(sp: Spectra, base: pd.DataFrame, illum: IlluminationSettings, edmax_table):
    st = sp.attrs["station_info"]
    ed_df, actual_wl = ed_series(sp, illum, st)
    edmax = edmax_by_date(ed_df, st, settings=illum, table=edmax_table)
    model = modelled_ed(ed_df, st, illum, edmax=edmax)
    centred = mape_centred(model, illum)
    daily = daily_metrics(model, edmax)
    daily.insert(0, "station", sp.station)
    daily["actual_wl"] = actual_wl
    key = pd.DatetimeIndex(base["time_utc"]).floor("us")
    c = centred.set_index("time_utc")

    def take(col):
        return c[col].reindex(key).to_numpy()

    cols = pd.DataFrame({
        "ed560": take("ed"), "ed560_model": take("ed_model").astype(float),
        "ed560_rel_error_percent": take("rel_error_percent").astype(float), "ed_max": take("ed_max").astype(float),
        "illum_n_points": pd.Series(take("n_points_window")).fillna(0).astype(int).to_numpy(),
        "illum_mape": take("mape_window").astype(float),
        "illum_reason": pd.Series(take("reason")).fillna("NO_ED").to_numpy(dtype=object),
    }, index=base.index)
    cols["illumination_ok"] = pd.Series(take("decision"), index=base.index).eq("retain").to_numpy()
    return cols, model, daily


def _pairs_and_summary(base: pd.DataFrame, meas: pd.DataFrame, overpasses: pd.DataFrame, model: pd.DataFrame,
                       sp: Spectra, settings: Settings, illum: IlluminationSettings):
    st = sp.attrs["station_info"]
    context = max(float(settings.context_min), float(settings.window_min))
    pr = pair(base, overpasses, window_min=context)
    if pr.empty:
        return pr, pd.DataFrame()
    used = overpasses.loc[sorted(pr["overpass_id"].unique())]
    ill = mape_window(model, used["time_utc"], st, illum)
    ill.index = used.index
    pr["in_window"] = pr["abs_delta_min"] <= float(settings.window_min)
    pr = pr.drop(columns=["is_closest", "station", "time_utc"])
    for src, dst in (("ed_max", "illum_ed_max"), ("mape_window", "illum_mape_window"), ("mape_day", "illum_mape_day"),
                     ("n_points_window", "illum_n_points_window"), ("decision", "illum_decision"),
                     ("reason", "illum_reason_overpass")):
        pr[dst] = pr["overpass_id"].map(ill[src].astype(object))
    pr["illumination_ok"] = pr["illum_decision"].eq("retain").to_numpy()
    drop = ["illumination_ok", "insitu_usable", "reason", "illum_n_points", "illum_mape", "illum_reason"]
    m = meas.drop(columns=[c for c in drop if c in meas.columns])
    pr = pr.merge(m, left_on="measurement_index", right_index=True, how="left")
    add_usable(pr, {**MEASUREMENT_CHECKS, **ILLUMINATION_CHECK})

    def nearest(mask):
        flag = np.zeros(len(pr), dtype=bool)
        sub = pr[mask]
        if len(sub):
            flag[pr.index.get_indexer(sub.groupby("overpass_id")["abs_delta_min"].idxmin().to_numpy())] = True
        return flag

    pr["is_closest"] = nearest(pr["in_window"])
    pr["is_closest_usable"] = nearest(pr["in_window"] & pr["insitu_usable"])
    first = ["station", "overpass_id", "product", "platform", "sensor", "overpass_time_utc", "time_utc", "time_local",
             "delta_min", "abs_delta_min", "in_window", "is_closest", "is_closest_usable", "insitu_usable", "reason",
             "illumination_ok", "illum_decision", "illum_reason_overpass", "illum_mape_window", "illum_mape_day",
             "illum_n_points_window", "illum_ed_max"]
    pr = pr[first + [c for c in pr.columns if c not in first]].sort_values(["overpass_time_utc", "time_utc"])
    pr = pr.reset_index(drop=True)

    rows = []
    for oid, g in pr.groupby("overpass_id", sort=False):
        o = used.loc[oid]
        win = g[g["in_window"]]
        closest = win[win["is_closest"]]
        usable = win[win["is_closest_usable"]]
        row = {"station": sp.station, "overpass_id": oid, "product": o["product"], "tile": o.get("tile", ""),
               "platform": o["platform"], "sensor": o["sensor"], "overpass_time_utc": o["time_utc"],
               "n_context": len(g), "n_in_window": len(win),
               "n_usable_in_window": int(win["insitu_usable"].sum()),
               "illum_decision": ill.loc[oid, "decision"], "illum_reason": ill.loc[oid, "reason"],
               "illum_mape_window": ill.loc[oid, "mape_window"], "illum_mape_day": ill.loc[oid, "mape_day"],
               "illum_n_points_window": ill.loc[oid, "n_points_window"], "illum_ed_max": ill.loc[oid, "ed_max"],
               "closest_time_utc": closest["time_utc"].iloc[0] if len(closest) else pd.NaT,
               "closest_delta_min": closest["delta_min"].iloc[0] if len(closest) else np.nan,
               "closest_usable": bool(closest["insitu_usable"].iloc[0]) if len(closest) else False,
               "closest_reason": closest["reason"].iloc[0] if len(closest) else "NO_MEASUREMENT_IN_WINDOW",
               "matchup_usable": bool(len(usable)),
               "usable_time_utc": usable["time_utc"].iloc[0] if len(usable) else pd.NaT,
               "usable_delta_min": usable["delta_min"].iloc[0] if len(usable) else np.nan}
        if len(usable) and o["platform"]:
            row.update(platform_bands(usable.iloc[0], o["platform"]))
        rows.append(row)
    summary = pd.DataFrame(rows)
    for col in ("overpass_time_utc", "closest_time_utc", "usable_time_utc"):
        summary[col] = pd.to_datetime(summary[col], utc=True)
    return pr, summary


def process_station(sp: Spectra, settings: Settings, overpasses: pd.DataFrame, results: dict, tasks: list,
                    base: pd.DataFrame, not_fitted: np.ndarray, edmax_table=None) -> dict:
    """Tables of one station from its 3C results (see :func:`process`)."""
    illum = settings.illumination()
    three, rrs = _threec_columns(base, tasks, results, settings, not_fitted)
    q = qwip(MODEL_GRID.astype(float), rrs, threshold=settings.qwip_max)
    ill, model, daily = _illumination(sp, base, illum, edmax_table)
    meas = pd.concat([base, three], axis=1)
    meas = pd.concat([meas, q.set_index(meas.index), ill], axis=1)
    add_usable(meas, {**MEASUREMENT_CHECKS, **ILLUMINATION_CHECK})
    sensors = list(settings.sensors) if settings.sensors else available_sensors()
    bands = resample(MODEL_GRID.astype(float), rrs, sensors, min_coverage=settings.min_coverage)
    bands = bands[band_columns(bands.columns)].set_index(meas.index)
    meas = pd.concat([meas, bands], axis=1)
    hyper = pd.concat([meas[["station", "time_utc"]],
                       pd.DataFrame(rrs, columns=[f"rrs_{w}" for w in MODEL_GRID], index=meas.index)], axis=1)
    pairs, summary = (pd.DataFrame(), pd.DataFrame())
    if overpasses is not None and len(overpasses):
        own = overpasses_for_station(overpasses, sp.attrs["station_info"])
        if len(own):
            pairs, summary = _pairs_and_summary(base, meas, own, model, sp, settings, illum)
    return {"measurements": meas, "pairs": pairs, "summary": summary, "hyperspectral": hyper, "daily": daily}


def _check_settings(s: Settings) -> None:
    """Raise ValueError for a setting that would otherwise fail only after the fits."""
    if s.fit not in ("all", "window"):
        raise ValueError("fit must be 'all' or 'window'")
    if str(s.threec).lower() not in available_models():
        raise ValueError(f"Unknown 3C implementation {s.threec!r}. Available: {', '.join(available_models())}")
    if not 0.0 <= float(s.min_coverage) <= 1.0:
        raise ValueError("min_coverage must lie between 0 and 1")
    for name in ("window_min", "illum_window_min", "context_min", "meteo_tolerance_min"):
        if not float(getattr(s, name)) >= 0:
            raise ValueError(f"{name} must be zero or more minutes")
    for sensor in s.sensors or ():
        load_srf(sensor)  # raises for a sensor without a response file


def _check_writable(out: Path) -> None:
    """Raise PermissionError when an output file of an earlier run cannot be written again."""
    for file in [*TABLES.values(), RUN_SETTINGS]:
        path = out / file
        if path.is_file():
            try:
                with open(path, "a", encoding="utf-8"):
                    pass
            except OSError as exc:
                raise PermissionError(f"Cannot write {path}. Is the file open in another program?") from exc


def _versions() -> dict:
    out = {}
    for name in _LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def edmax_table(l1, station=None, settings: IlluminationSettings | None = None, progress: bool = False) -> pd.DataFrame:
    """EdMax per station and local date from the L1 files ``l1``, without any 3C fit.

    Only the band of the illumination criterion (nearest 560 nm) is kept of every file, so a
    station archive of several years can be read. Returns ``station``, ``date_local``, ``ed_max``,
    ``ed_max_source``, ``n_noon_samples`` and ``n_noon_days``: the values that :func:`process`
    computes for the same files, in the layout that it reads as ``edmax``.
    """
    s = settings or IlluminationSettings()
    spectra = read_l1_folder(l1, station=station, progress=progress, band=s.target_wl, band_tol=s.wl_tol)
    if not spectra:
        raise ValueError(f"No L1 measurements found in {l1}")
    parts = []
    for sp in spectra:
        st = _station_with_coordinates(sp)
        ed_df, _ = ed_series(sp, s, st)
        part = edmax_by_date(ed_df, st, settings=s)
        part.insert(0, "station", sp.station)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def process(l1, out_dir, settings: Settings | None = None, products=None, times=None, meteo=None, edmax=None,
            station=None) -> dict:
    """Process the L1 files ``l1`` (folder, file or list) and write the outputs to ``out_dir``.

    ``products`` are Sentinel-2 or Sentinel-3 product names (a text file, a folder or a list) and
    ``times`` a CSV file of overpass times. Without either, each measurement is checked in a window
    centred on itself and no pairs or summary are written. ``meteo`` is a CSV file of RH, pressure
    and water temperature, ``edmax`` a CSV file of EdMax per date and ``station`` a station for all
    files. The settings and the small input files are checked before the L1 files are read and the
    fits start. Returns the tables as DataFrames.
    """
    s = settings or Settings()
    _check_settings(s)
    overpasses = load_overpasses(products, times)
    if s.fit == "window" and overpasses.empty:
        raise ValueError("fit='window' fits the measurements in the matchup windows and needs overpass times: "
                         "give products or times, or fit all measurements")
    meteo_table = read_meteo_csv(meteo) if meteo else None
    edmax_rows = read_edmax_csv(edmax) if edmax else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _check_writable(out)
    spectra = read_l1_folder(l1, station=station, progress=s.progress)
    if not spectra:
        raise ValueError(f"No L1 measurements found in {l1}")

    prepared = []
    all_tasks = []
    for sp in spectra:
        base = _base_table(sp, s, meteo_table)
        l1_usable = (base["spectra_finite"] & base["spectra_positive"]).to_numpy()
        sun_up = base["sza"].to_numpy() < 90
        fit_mask = l1_usable & sun_up
        not_fitted = np.where(~l1_usable, "not fitted: L1 spectra",
                              np.where(~sun_up, "not fitted: sun below the horizon", ""))
        if s.fit == "window":
            near = np.zeros(len(base), dtype=bool)
            own = overpasses_for_station(overpasses, sp.attrs["station_info"])
            if len(own):
                near[pair(base, own, window_min=s.window_min)["measurement_index"].to_numpy(dtype=int)] = True
            not_fitted = np.where(fit_mask & ~near, "not fitted: outside the matchup windows", not_fitted)
            fit_mask &= near
        tasks = _tasks(sp, base, fit_mask, s)
        prepared.append((sp, base, tasks, not_fitted.astype(object)))
        all_tasks += tasks

    stats = {}
    results = run_fits(all_tasks, s, cache_dir=out / "cache" / s.threec, stats=stats)
    parts = [process_station(sp, s, overpasses, results, tasks, base, nf, edmax_rows)
             for sp, base, tasks, nf in prepared]
    tables = {}
    for name in TABLES:
        frames = [p[name] for p in parts if len(p[name])]
        tables[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(overpasses) and not len(tables["summary"]):
        context = max(float(s.context_min), float(s.window_min))
        warnings.warn(f"{len(overpasses)} overpasses were read, but none has a measurement of a station it applies "
                      f"to within {context:g} min. The pairs table and the overpass summary are not written.")

    for name, file in TABLES.items():
        path = out / file
        if len(tables[name]):
            write_csv(tables[name], path)
        elif path.is_file():
            path.unlink()  # table of an earlier run in this folder that this run does not have
    read_keys = ("skipped_files", "n_duplicates_dropped", "n_invalid_times_dropped", "n_masked_values")
    run = {
        "package": "wispstation-rrs", "version": __version__, "versions": _versions(), "settings": asdict(s),
        "illumination": asdict(s.illumination()),
        "sensors": list(s.sensors) if s.sensors else available_sensors(),
        "inputs": {"l1": str(l1),
                   "products": None if products is None else [str(p) for p in np.atleast_1d(products)],
                   "times": None if times is None else str(times), "meteo": None if meteo is None else str(meteo),
                   "edmax": None if edmax is None else str(edmax),
                   "station": None if station is None else str(station)},
        "files": {sp.station: sp.attrs.get("files", []) for sp in spectra},
        "read": {sp.station: {key: sp.attrs.get(key) for key in read_keys} for sp in spectra},
        "counts": {"measurements": int(len(tables["measurements"])),
                   "fitted": int(tables["measurements"]["threec_fitted"].sum()),
                   "fits_from_cache": int(stats.get("cached", 0)),
                   "usable": int(tables["measurements"]["insitu_usable"].sum()),
                   "overpasses_read": int(len(overpasses)),
                   "overpasses": int(len(tables["summary"])),
                   "matchups_usable": int(tables["summary"]["matchup_usable"].sum()) if len(tables["summary"]) else 0},
    }
    (out / RUN_SETTINGS).write_text(json.dumps(run, indent=1, default=str), encoding="utf-8")
    if s.plots:
        from .plots import plot_run
        plot_run(tables, out / "plots", s)
    return tables
