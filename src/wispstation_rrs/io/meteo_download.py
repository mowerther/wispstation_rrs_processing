"""Download of relative humidity and air pressure for the days of L1 measurements.

:func:`meteo_table` reads the times and stations of L1 files and returns the hourly table that
the processing reads as its meteo input: ``time_utc``, ``station``, ``rh_percent`` (relative
humidity at 2 m), ``pressure_hpa`` (air pressure reduced to mean sea level, as in the paper
processing) and an empty ``water_temperature_c``, for which the processing uses its default.

Sources
    ``alplakes``    MeteoSwiss COSMO and ICON reanalysis from an Alplakes server (Eawag), the
                    source of the paper processing. The public server does not serve these
                    routes: the address of a server that does is given as ``api_url`` or in the
                    variable ``ALPLAKES_API_URL``.
    ``open-meteo``  The archive of Open-Meteo, a public reanalysis for any place on Earth.

A request sends the coordinates of the station and the dates of the measurements to the service.
Only the standard library is used: no further package is needed.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .. import __version__

SOURCES = ("alplakes", "open-meteo")
COLUMNS = ["time_utc", "station", "rh_percent", "pressure_hpa", "water_temperature_c"]
ALPLAKES_URL = "https://alplakes-api.eawag.ch"
ALPLAKES_URL_VARIABLE = "ALPLAKES_API_URL"
# MeteoSwiss reanalysis products of the Alplakes API: (route, model), the earlier product first
ALPLAKES_PRODUCTS = (("cosmo", "VNXQ34"), ("icon", "kenda-ch1"))
ALPLAKES_VARIABLES = {"rh_percent": "RELHUM_2M", "pressure_hpa": "PMSL"}
ALPLAKES_DAYS_PER_REQUEST = 31
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_VARIABLES = {"rh_percent": "relative_humidity_2m", "pressure_hpa": "pressure_msl"}
OPEN_METEO_DAYS_PER_REQUEST = 366
# a measurement takes the meteo row nearest in time, so the hours next to a day are needed as well
MARGIN = pd.Timedelta(minutes=90)
TIMEOUT_S = 60
RETRIES = 2


class NotServed(LookupError):
    """The server answered that the address does not exist (HTTP 404)."""


def _get_json(url: str):
    """The JSON answer of ``url``. Time-outs, busy servers and server errors are tried again."""
    request = urllib.request.Request(url, headers={"User-Agent": f"wispstation-rrs/{__version__}",
                                                   "Accept": "application/json"})
    host = urllib.parse.urlsplit(url).netloc
    error = ""
    for attempt in range(RETRIES + 1):
        if attempt:
            time.sleep(2.0 * attempt)
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise NotServed(url) from exc
            error = f"HTTP {exc.code} {_reason(exc)}"
            if exc.code != 429 and exc.code < 500:
                break  # the request itself is refused: another try gives the same answer
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            error = str(getattr(exc, "reason", exc))
        except ValueError as exc:
            raise ConnectionError(f"{host} did not answer with JSON: {exc}") from exc
    raise ConnectionError(f"The download from {host} failed: {error}")


def _reason(exc: urllib.error.HTTPError) -> str:
    """The explanation in the body of an error answer, or the standard reason."""
    try:
        body = json.loads(exc.read().decode("utf-8"))
    except (ValueError, OSError):
        return str(exc.reason)
    text = body.get("reason") or body.get("detail") if isinstance(body, dict) else None
    return str(text) if text else str(exc.reason)


def _date_runs(days, longest: int, gap: int = 1) -> list[tuple[date, date]]:
    """Group sorted dates into (first, last) runs of at most ``longest`` days, split at gaps over ``gap`` days."""
    runs = []
    for day in sorted(set(days)):
        if runs and (day - runs[-1][1]).days <= gap and (day - runs[-1][0]).days < longest:
            runs[-1][1] = day
        else:
            runs.append([day, day])
    return [(a, b) for a, b in runs]


def _hourly(times, values: dict) -> pd.DataFrame:
    out = pd.DataFrame({"time_utc": pd.to_datetime(list(times), utc=True)})
    for name, data in values.items():
        out[name] = pd.to_numeric(pd.Series(list(data), dtype=object), errors="coerce").to_numpy(dtype=float)
    return out


def needed_days(times) -> list[date]:
    """UTC dates that hold the measurement times and the 90 min before and after each of them."""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    days = set((t - MARGIN).date) | set((t + MARGIN).date)
    return sorted(days)


def open_meteo(lat: float, lon: float, days) -> tuple[pd.DataFrame, list[str]]:
    """Hourly relative humidity and sea-level pressure of ``days`` (UTC dates) from Open-Meteo.

    Returns the table (``time_utc``, ``rh_percent``, ``pressure_hpa``) and notes on the grid point.
    """
    parts, notes = [], []
    for first, last in _date_runs(days, OPEN_METEO_DAYS_PER_REQUEST, gap=7):
        query = urllib.parse.urlencode({
            "latitude": f"{lat:.5f}", "longitude": f"{lon:.5f}", "start_date": first.isoformat(),
            "end_date": last.isoformat(), "hourly": ",".join(OPEN_METEO_VARIABLES.values()), "timezone": "GMT"})
        try:
            answer = _get_json(f"{OPEN_METEO_URL}?{query}")
        except NotServed as exc:
            raise ConnectionError(f"Open-Meteo has no archive at {OPEN_METEO_URL} (HTTP 404)") from exc
        hourly = answer.get("hourly") or {}
        missing = [v for v in ("time", *OPEN_METEO_VARIABLES.values()) if v not in hourly]
        if missing:
            raise ValueError(f"The answer of Open-Meteo holds no {', '.join(missing)}")
        unit = (answer.get("hourly_units") or {}).get(OPEN_METEO_VARIABLES["pressure_hpa"], "hPa")
        if unit != "hPa":
            raise ValueError(f"Open-Meteo gave the pressure in {unit}, expected hPa")
        parts.append(_hourly(hourly["time"], {name: hourly[var] for name, var in OPEN_METEO_VARIABLES.items()}))
        note = (f"grid point {float(answer.get('latitude', np.nan)):.3f} N, "
                f"{float(answer.get('longitude', np.nan)):.3f} E, {float(answer.get('elevation', np.nan)):.0f} m")
        if note not in notes:
            notes.append(note)
    return pd.concat(parts, ignore_index=True), notes


def _alplakes_products(api_url: str) -> list[dict]:
    """Period of each MeteoSwiss reanalysis product of the server: route, model, first, last, missing dates."""
    products = []
    for route, model in ALPLAKES_PRODUCTS:
        for item in _get_json(f"{api_url}/meteoswiss/{route}/metadata"):
            if str(item.get("model", "")).lower() != model.lower():
                continue
            products.append({"route": route, "model": item["model"],
                             "first": date.fromisoformat(str(item["start_date"])[:10]),
                             "last": date.fromisoformat(str(item["end_date"])[:10]),
                             "missing": {str(d)[:10] for d in item.get("missing_dates") or []}})
    return products


def _pressure_hpa(variable: dict) -> list:
    """Pressure values in hPa. MeteoSwiss gives PMSL in Pa."""
    data = pd.to_numeric(pd.Series(list(variable["data"]), dtype=object), errors="coerce").to_numpy(dtype=float)
    unit = str(variable.get("unit", "")).strip().lower()
    if unit in ("hpa", "mbar") or not np.isfinite(data).any():
        return list(data)
    # without a known unit, values of the size of 100000 are Pa
    in_pa = unit == "pa" or float(np.nanmedian(data)) > 2000.0
    return list(data / 100.0 if in_pa else data)


def alplakes(lat: float, lon: float, days, api_url: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Hourly relative humidity and sea-level pressure of ``days`` (UTC dates) from an Alplakes server.

    Each date is taken from the COSMO reanalysis where the server holds it, and from the ICON
    reanalysis otherwise. Returns the table (``time_utc``, ``rh_percent``, ``pressure_hpa``) and
    notes on the products and the grid point.
    """
    api_url = (api_url or os.environ.get(ALPLAKES_URL_VARIABLE) or ALPLAKES_URL).rstrip("/")
    try:
        products = _alplakes_products(api_url)
        by_product: dict[int, list] = {}
        without = []
        for day in sorted(set(days)):
            held = [i for i, p in enumerate(products)
                    if p["first"] <= day <= p["last"] and day.isoformat() not in p["missing"]]
            if held:
                by_product.setdefault(held[0], []).append(day)
            else:
                without.append(day.isoformat())
        if without:
            shown = ", ".join(without[:5]) + (f" and {len(without) - 5} more" if len(without) > 5 else "")
            raise ValueError(f"The Alplakes server at {api_url} holds no MeteoSwiss reanalysis for {shown}. "
                             "Use --source open-meteo for these days.")
        parts, notes = [], []
        variables = "&".join(f"variables={v}" for v in ALPLAKES_VARIABLES.values())
        for i, product_days in by_product.items():
            p = products[i]
            for first, last in _date_runs(product_days, ALPLAKES_DAYS_PER_REQUEST):
                answer = _get_json(f"{api_url}/meteoswiss/{p['route']}/point/reanalysis/{p['model']}/"
                                   f"{first:%Y%m%d}/{last:%Y%m%d}/{lat:.5f}/{lon:.5f}?{variables}")
                held = answer.get("variables") or {}
                missing = [v for v in ALPLAKES_VARIABLES.values() if v not in held]
                if missing or "time" not in answer:
                    raise ValueError(f"The answer of the Alplakes server holds no {', '.join(missing) or 'time'}")
                parts.append(_hourly(answer["time"], {
                    "rh_percent": held[ALPLAKES_VARIABLES["rh_percent"]]["data"],
                    "pressure_hpa": _pressure_hpa(held[ALPLAKES_VARIABLES["pressure_hpa"]])}))
                distance = (answer.get("distance") or {}).get("data")
                note = (f"MeteoSwiss {p['route'].upper()} reanalysis {p['model']}, grid point "
                        f"{float(answer.get('lat', np.nan)):.3f} N, {float(answer.get('lng', np.nan)):.3f} E")
                if distance is not None:
                    note += f", {float(distance):.0f} m from the station"
                if note not in notes:
                    notes.append(note)
    except NotServed as exc:
        raise ConnectionError(
            f"The Alplakes server at {api_url} does not serve the MeteoSwiss data (HTTP 404). The public server "
            "keeps these routes for Eawag. Give the address of a server that serves them with --api-url or the "
            f"variable {ALPLAKES_URL_VARIABLE}, or use --source open-meteo.") from exc
    return pd.concat(parts, ignore_index=True), notes


_HEADERS = {
    "alplakes": "Source: Alplakes API of Eawag, reanalysis of MeteoSwiss. Data: Alplakes, Eawag (CC BY 4.0).",
    "open-meteo": "Source: archive of Open-Meteo (https://open-meteo.com), reanalysis at the grid point nearest "
                  "each station. Weather data by Open-Meteo.com (CC BY 4.0).",
}


def meteo_table(l1, station=None, source: str = "alplakes", api_url: str | None = None,
                progress: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Download the meteo table for the measurements of the L1 files ``l1``.

    ``station`` assigns all files to one station, as in the processing. Returns the table with the
    columns of a meteo CSV file, one row per station and hour of the days with measurements, and
    the notes that :func:`write_meteo_csv` puts at the head of the file.
    """
    from . import read_l1_folder

    if source not in SOURCES:
        raise ValueError(f"Unknown meteo source {source!r}. Available: {', '.join(SOURCES)}")
    # one band is enough: only the times and the stations of the files are needed
    spectra = read_l1_folder(l1, station=station, progress=progress, band=560.0, band_tol=50.0)
    if not spectra:
        raise ValueError(f"No L1 measurements found in {l1}")
    notes = ["Meteorological inputs of the 3C fits, hourly, for the option --meteo of wisp-rrs process.",
             _HEADERS[source],
             "rh_percent: relative humidity at 2 m. pressure_hpa: air pressure reduced to mean sea level.",
             "water_temperature_c is empty: the fits use the default water temperature."]
    parts = []
    for sp in spectra:
        st = sp.attrs["station_info"]
        if not (np.isfinite(st.lat) and np.isfinite(st.lon)):
            raise ValueError(f"Station {sp.station} has no coordinates: give --station with --lat and --lon")
        days = needed_days(sp.meta["time_utc"])
        if source == "alplakes":
            part, info = alplakes(st.lat, st.lon, days, api_url)
        else:
            part, info = open_meteo(st.lat, st.lon, days)
        wanted = {d.isoformat() for d in days}
        part = part[part["time_utc"].dt.strftime("%Y-%m-%d").isin(wanted)]
        part = part.dropna(subset=["rh_percent", "pressure_hpa"], how="all")
        part = part.drop_duplicates("time_utc").sort_values("time_utc")
        if part.empty:
            raise ValueError(f"{source} gave no values for station {sp.station} on {days[0]} to {days[-1]}")
        part = part.assign(station=sp.station, water_temperature_c=np.nan)
        parts.append(part[COLUMNS])
        notes += [f"{sp.station}: {line}" for line in info]
    return pd.concat(parts, ignore_index=True), notes


def write_meteo_csv(table: pd.DataFrame, path, notes=()) -> Path:
    """Write a meteo table with ``notes`` as comment lines at its head."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = table.copy()
    out["time_utc"] = out["time_utc"].map(lambda t: pd.Timestamp(t).isoformat())
    with open(path, "w", encoding="utf-8", newline="") as f:
        for line in notes:
            f.write(f"# {line}\n")
        out.to_csv(f, index=False, float_format="%.10g", na_rep="", lineterminator="\n")
    return path
