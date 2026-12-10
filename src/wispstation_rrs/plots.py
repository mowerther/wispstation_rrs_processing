"""Plots of a run: illumination per overpass, measured against modelled Ed(560), QWIP and spectra.

The illumination plot follows the layout of Figure 2 of the paper: the clear sky sine model of
the day (black) with the band of the MAPE limit around it, the measurements within the window of
the illumination criterion (green inside the band, red outside) and the other measurements of
the day (orange), over the local time. The window and the limit are those of the run. The note
under the plot gives the MAPE over the window, the MAPE over the day and the decision.

Every figure explains its own marks in a legend under the plot. The figures are built without
pyplot, so a notebook or a script that imports this module keeps its own plotting backend.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .geometry import seconds_of_day
from .qc.illumination import build_sin_curve
from .qc.qwip import QWIP_COEFFICIENTS
from .stations import STATIONS
from .table import RUN_SETTINGS, TABLES, read_table

ENVELOPE = "#f2a7a7"
MODEL_LINE = "#111111"
LIMIT_LINE = "#555555"
INSIDE = "#1B8A3A"
OUTSIDE = "#C62828"
CONTEXT = "#F2A01F"
ALL_POINTS = "#A9A9A9"
GRID = "#D7D7D7"
DPI = 200
IRRADIANCE_UNIT = r"[W m$^{-2}$ nm$^{-1}$]"

# reason codes of the illumination criterion -> outcome in the note of the illumination plot
_ILLUMINATION_OUTCOME = {
    "OK": "passed",
    "MAPE_GT_THRESHOLD": "not passed",
    "INSUFFICIENT_POINTS": "not passed, too few measurements near the overpass",
    "NO_WISP_WINDOW_DATA": "not passed, no measurement near the overpass",
}
# reason codes of the measurement checks -> words in the legend of the spectra plot
_REASON = {
    "L1_FLAG": "L1 quality flag",
    "L1_NOT_FINITE": "missing values in L1",
    "L1_NOT_POSITIVE": "L1 values of zero or less",
    "SZA": "sun too low",
    "THREEC": "no 3C fit",
    "QWIP": "QWIP beyond the limit",
    "ILLUMINATION": "illumination criterion not passed",
}


def _text(value) -> str:
    """Text of a table cell: empty for a missing value (NaN after reading a CSV file back)."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA or value is pd.NaT:
        return ""
    return str(value).strip()


def _name(code) -> str:
    """Station name for the built-in stations, the code otherwise."""
    st = STATIONS.get(str(code))
    return st.name if st is not None else str(code)


def _platform(value) -> str:
    """Platform as written in a title: ``S2B`` becomes Sentinel-2B, other labels stay."""
    text = _text(value)
    known = re.fullmatch(r"S([23])([A-D])", text)
    return f"Sentinel-{known.group(1)}{known.group(2)}" if known else text


def _overpass_words(platform, when: str) -> str:
    name = _platform(platform)
    return f"{name} overpass at {when}" if name else f"Overpass at {when}"


def _local(values) -> pd.Series:
    """Naive local clock times from ISO strings with a UTC offset."""
    return pd.Series([pd.Timestamp(v).tz_localize(None) if pd.notna(v) else pd.NaT for v in values])


def _hours(ts: pd.Series) -> np.ndarray:
    return (ts.dt.hour + ts.dt.minute / 60 + ts.dt.second / 3600 + ts.dt.microsecond / 3.6e9).to_numpy(dtype=float)


def _offset_near(frame: pd.DataFrame, t_utc):
    """UTC offset of the local time of the measurement of ``frame`` nearest ``t_utc``."""
    nearest = (frame["time_utc"] - pd.Timestamp(t_utc)).abs().to_numpy().argmin()
    return pd.Timestamp(frame["time_local"].iloc[int(nearest)]).tz


def _pct(value) -> str:
    return "not available" if value is None or not np.isfinite(float(value)) else f"{float(value):.1f} %"


def _figure(width: float, height: float):
    fig = Figure(figsize=(width, height))
    ax = fig.subplots()
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.5, alpha=0.55)
    ax.tick_params(labelsize=9)
    return fig, ax


def _points(colour: str, label: str, size: float = 6.0, edge: bool = True, alpha: float = 0.95) -> Line2D:
    return Line2D([], [], linestyle="none", marker="o", markersize=size, markerfacecolor=colour, alpha=alpha,
                  markeredgecolor="black" if edge else "none", markeredgewidth=0.35, label=label)


def _explain(ax, handles: list, note: str = "", title: str | None = None) -> None:
    """Legend under the axes and, under the legend, a note."""
    legend = ax.legend(handles=handles, title=title, loc="upper left", bbox_to_anchor=(0.0, -0.17), frameon=False,
                       fontsize=8, title_fontsize=8, alignment="left", borderaxespad=0.0, borderpad=0.0,
                       handlelength=1.9, labelspacing=0.4)
    if note:
        ax.annotate(note, xy=(0.0, 0.0), xycoords=legend, xytext=(0, -7), textcoords="offset points", ha="left",
                    va="top", fontsize=8, linespacing=1.4)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    return path


def plot_illumination(day: pd.DataFrame, daily_row: pd.Series, overpass: pd.Series, settings, path) -> Path | None:
    """Illumination plot of one overpass (``day``: the measurements of the station on that local date).

    ``settings`` gives ``illum_window_min`` (window of the MAPE), ``mape_max`` (its limit, %) and
    the ``shift_min`` and ``exponent`` of the sine model. Missing values take the defaults.
    """
    shift = float(getattr(settings, "shift_min", 8.0))
    exponent = float(getattr(settings, "exponent", 1.8))
    window = float(getattr(settings, "illum_window_min", 15.0))
    limit = float(getattr(settings, "mape_max", 20.0))
    ed_max = float(daily_row.get("ed_max", np.nan))
    if pd.isna(daily_row.get("sunrise_local")) or pd.isna(daily_row.get("sunset_local")):
        return None
    sunrise = seconds_of_day(pd.Timestamp(daily_row["sunrise_local"]))
    sunset = seconds_of_day(pd.Timestamp(daily_row["sunset_local"]))
    hours = _hours(_local(day["time_local"]))
    measured = day["ed560"].to_numpy(dtype=float)
    model_pts = day["ed560_model"].to_numpy(dtype=float)
    ov_local = pd.Timestamp(overpass["overpass_time_utc"]).tz_convert(
        _offset_near(day, overpass["overpass_time_utc"])).tz_localize(None)
    ov_hour = _hours(pd.Series([ov_local]))[0]
    in_window = np.abs(hours - ov_hour) * 60 <= window + 1e-9
    valid = np.isfinite(model_pts) & (model_pts > 0) & np.isfinite(measured)
    inside = valid & (np.abs(measured - model_pts) <= limit / 100.0 * model_pts)

    fig, ax = _figure(6.2, 4.3)
    if np.isfinite(ed_max):
        t, ed = build_sin_curve(sunset - sunrise, ed_max, shift, exponent)
        th = (sunrise + t) / 3600.0
        low, high = np.maximum((1 - limit / 100.0) * ed, 0), (1 + limit / 100.0) * ed
        ax.fill_between(th, low, high, color=ENVELOPE, alpha=0.35, zorder=0, lw=0)
        ax.plot(th, ed, color=MODEL_LINE, lw=1.7, zorder=1)
    ax.axvline(ov_hour, color=LIMIT_LINE, lw=0.8, ls=":", zorder=1)
    ax.scatter(hours[~in_window], measured[~in_window], color=CONTEXT, s=17, alpha=0.62, edgecolor="none", zorder=2)
    for mask, colour in ((in_window & inside, INSIDE), (in_window & ~inside, OUTSIDE)):
        ax.scatter(hours[mask], measured[mask], color=colour, s=34, alpha=0.95, edgecolor="black", lw=0.35, zorder=3)
    lo = max(0, int(np.floor(min(np.nanmin(hours), sunrise / 3600))))
    hi = min(24, int(np.ceil(max(np.nanmax(hours), sunset / 3600))))
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, None)
    ax.set_xlabel("Local time [hours]", fontsize=10)
    ax.set_ylabel(f"Downwelling irradiance at 560 nm {IRRADIANCE_UNIT}", fontsize=9.5)
    ax.set_title(f"{_name(overpass['station'])}, {daily_row['date_local']}\n"
                 f"{_overpass_words(overpass.get('platform'), f'{ov_local:%H:%M} local time')}", fontsize=11, pad=6)

    near = f"within {window:g} min of the overpass"
    handles = [
        Line2D([], [], color=MODEL_LINE, lw=1.7, label="Clear sky model of the day"),
        Patch(facecolor=ENVELOPE, alpha=0.35, label=f"Within {limit:g} % of the model"),
        Line2D([], [], color=LIMIT_LINE, lw=0.8, ls=":", label="Time of the overpass"),
        _points(INSIDE, f"Measured {near}, within {limit:g} % of the model"),
        _points(OUTSIDE, f"Measured {near}, further than {limit:g} % from the model"),
        _points(CONTEXT, "Measured at other times of the day", size=4.5, edge=False, alpha=0.62),
    ]
    reason = _text(overpass.get("illum_reason"))
    outcome = _ILLUMINATION_OUTCOME.get(reason, "not passed, no model for this day" if reason else "not available")
    note = ("Mean absolute percentage error of the measurements against the model (MAPE):\n"
            f"{_pct(overpass.get('illum_mape_window'))} {near}, {_pct(daily_row.get('mape_day'))} over the whole day.\n"
            f"Illumination criterion (MAPE {near} of {limit:g} % or less): {outcome}.")
    _explain(ax, handles, note)
    return _save(fig, Path(path))


def plot_ed_scatter(meas: pd.DataFrame, pairs: pd.DataFrame, station: str, path, settings=None) -> Path:
    """Measured against modelled Ed(560): all measurements and those of the retained overpasses.

    ``settings`` gives ``window_min`` (matchup window) and ``mape_max`` (limit of the MAPE, %).
    """
    window = float(getattr(settings, "window_min", 15.0))
    limit = float(getattr(settings, "mape_max", 20.0))
    m = meas[meas["station"] == station]
    x, y = m["ed560_model"].to_numpy(dtype=float), m["ed560"].to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    sel = np.zeros(len(m), dtype=bool)
    if len(pairs):
        p = pairs[(pairs["station"] == station) & pairs["in_window"] & pairs["illumination_ok"]]
        sel = m["time_utc"].isin(p["time_utc"]).to_numpy()
    lim = max(0.2, float(np.nanpercentile(np.r_[x[ok], y[ok]], 99.5)) * 1.06) if ok.any() else 1.0
    xx = np.linspace(0, lim, 300)
    factors = (1 - limit / 100.0, 1 + limit / 100.0)
    fig, ax = _figure(4.6, 4.4)
    ax.fill_between(xx, factors[0] * xx, factors[1] * xx, color=ENVELOPE, alpha=0.22, zorder=0, lw=0)
    ax.plot(xx, xx, color=MODEL_LINE, lw=1.3, zorder=1)
    for f in factors:
        ax.plot(xx, f * xx, color=LIMIT_LINE, lw=0.8, ls="--", alpha=0.8, zorder=1)
    ax.scatter(x[ok], y[ok], s=8, color=ALL_POINTS, alpha=0.32, edgecolor="none", zorder=2)
    s = ok & sel
    ax.scatter(x[s], y[s], s=28, color=INSIDE, alpha=0.94, edgecolor="black", lw=0.25, zorder=3)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(f"Clear sky model {IRRADIANCE_UNIT}", fontsize=10)
    ax.set_ylabel(f"Measured {IRRADIANCE_UNIT}", fontsize=10)
    ax.set_title(f"{_name(station)}\nDownwelling irradiance at 560 nm", fontsize=11, pad=6)
    handles = [
        Line2D([], [], color=MODEL_LINE, lw=1.3, label="Measured equal to the model (1:1 line)"),
        Line2D([], [], color=LIMIT_LINE, lw=0.8, ls="--", label=f"{limit:g} % above and below the model"),
        _points(ALL_POINTS, f"All measurements ({int(ok.sum())})", size=3.5, edge=False, alpha=0.6),
    ]
    if len(pairs):
        handles.append(_points(INSIDE, f"Within {window:g} min of an overpass that passed\n"
                                       f"the illumination criterion ({int(s.sum())})", size=5.5))
    _explain(ax, handles)
    return _save(fig, Path(path))


def plot_qwip(meas: pd.DataFrame, station: str, qwip_max: float, path) -> Path:
    """QWIP diagram: NDI(492, 665) against AVW with the QWIP polynomial and its limits."""
    m = meas[meas["station"] == station]
    avw, ndi = m["avw_nm"].to_numpy(dtype=float), m["ndi"].to_numpy(dtype=float)
    ok = m["qwip_ok"].to_numpy(dtype=bool)
    a = np.arange(400, 631)
    poly = np.polyval(QWIP_COEFFICIENTS, a)
    fig, ax = _figure(5.0, 4.2)
    ax.plot(a, poly, color=MODEL_LINE, lw=1.4)
    for d in (-qwip_max, qwip_max):
        ax.plot(a, poly + d, color=LIMIT_LINE, lw=0.8, ls="--")
    ax.scatter(avw[ok], ndi[ok], s=16, color=INSIDE, edgecolor="none", alpha=0.8)
    ax.scatter(avw[~ok], ndi[~ok], s=16, color=OUTSIDE, edgecolor="none", alpha=0.8)
    ax.set_xlim(440, 630)
    ax.set_ylim(-2.5, 2.0)
    ax.set_xlabel("Apparent visible wavelength, AVW [nm]", fontsize=10)
    ax.set_ylabel("Normalised difference index of the\nreflectance at 665 and 492 nm, NDI", fontsize=9.5)
    ax.set_title(f"{_name(station)}\nQuality Water Index Polynomial (QWIP)", fontsize=11, pad=6)
    shown = np.isfinite(avw) & np.isfinite(ndi)
    handles = [
        Line2D([], [], color=MODEL_LINE, lw=1.4, label="QWIP polynomial: the NDI expected at each AVW"),
        Line2D([], [], color=LIMIT_LINE, lw=0.8, ls="--", label=f"Limit: {qwip_max:g} above and below the polynomial"),
        _points(INSIDE, f"3C reflectance within the limit ({int((ok & shown).sum())})", size=4.5, edge=False,
                alpha=0.8),
        _points(OUTSIDE, f"3C reflectance beyond the limit ({int((~ok & shown).sum())})", size=4.5, edge=False,
                alpha=0.8),
    ]
    _explain(ax, handles)
    return _save(fig, Path(path))


def _outcome(row: pd.Series) -> str:
    """Time from the overpass and outcome of the quality criteria, for the legend of the spectra plot."""
    delta = float(row["delta_min"])
    when = f"{abs(delta):.1f} min {'before' if delta < 0 else 'after'} the overpass"
    if row["insitu_usable"]:
        return f"{when}: usable" + (", the nearest usable" if row["is_closest_usable"] else "")
    failed = [_REASON.get(code, code) for code in _text(row.get("reason")).split("+") if code and code != "OK"]
    return f"{when}: not usable" + (f"\n({', '.join(failed)})" if failed else "")


def plot_spectra(hyper: pd.DataFrame, pairs: pd.DataFrame, overpass: pd.Series, path, settings=None) -> Path | None:
    """3C Rrs of the measurements in the matchup window of one overpass.

    ``settings`` gives ``window_min`` (matchup window), which the title of the legend states.
    """
    p = pairs[(pairs["station"] == overpass["station"]) & (pairs["overpass_id"] == overpass["overpass_id"])
              & pairs["in_window"]]
    if p.empty:
        return None
    h = hyper[hyper["station"] == overpass["station"]].set_index("time_utc")
    cols = [c for c in hyper.columns if c.startswith("rrs_") and c[4:].isdigit()]
    wl = np.array([float(c[4:]) for c in cols])
    fig, ax = _figure(6.2, 4.0)
    handles = []
    for _, r in p.iterrows():
        if r["time_utc"] not in h.index:
            continue
        y = h.loc[r["time_utc"], cols].to_numpy(dtype=float)
        if r["insitu_usable"]:
            style = dict(color=INSIDE, lw=1.6 if r["is_closest_usable"] else 1.0)
        else:
            style = dict(color=OUTSIDE, lw=1.0, ls="--")
        handles += ax.plot(wl, y, label=_outcome(r), **style)
    ax.axhline(0, color=LIMIT_LINE, lw=0.6)
    ax.set_xlim(350, 900)
    ax.set_xlabel("Wavelength [nm]", fontsize=10)
    ax.set_ylabel("Remote sensing reflectance\n" + r"from the 3C model [sr$^{-1}$]", fontsize=9.5)
    when = f"{pd.Timestamp(overpass['overpass_time_utc']):%Y-%m-%d %H:%M} UTC"
    ax.set_title(f"{_name(overpass['station'])}\n{_overpass_words(overpass.get('platform'), when)}",
                 fontsize=11, pad=6)
    window = getattr(settings, "window_min", None)
    title = "Measurements paired with the overpass" if window is None else \
        f"Measurements within {float(window):g} min of the overpass"
    _explain(ax, handles, title=title)
    return _save(fig, Path(path))


def _plot_settings(settings) -> SimpleNamespace:
    """Windows, limits and sine model parameters from the run settings."""
    if hasattr(settings, "illumination"):
        il = settings.illumination()
        return SimpleNamespace(window_min=float(settings.window_min), qwip_max=float(settings.qwip_max),
                               illum_window_min=float(il.overpass_window_min), mape_max=float(il.mape_threshold),
                               shift_min=il.shift_min, exponent=il.exponent)
    return settings


def _file_tag(overpass: pd.Series) -> str:
    tag = f"{overpass['station']}_{pd.Timestamp(overpass['overpass_time_utc']):%Y%m%dT%H%M}"
    platform = re.sub(r"[^\w.-]+", "_", _text(overpass.get("platform")))
    return f"{tag}_{platform}" if platform else tag


def plot_run(tables: dict, out_dir, settings) -> list[Path]:
    """All plots of a run from its tables (see :func:`wispstation_rrs.batch.process`)."""
    out = Path(out_dir)
    meas, daily, hyper = tables["measurements"], tables["daily"], tables["hyperspectral"]
    pairs, summary = tables.get("pairs", pd.DataFrame()), tables.get("summary", pd.DataFrame())
    s = _plot_settings(settings)
    files = []
    for station in meas["station"].unique():
        files.append(plot_ed_scatter(meas, pairs, station, out / f"ed560_{station}.png", s))
        files.append(plot_qwip(meas, station, float(s.qwip_max), out / f"qwip_{station}.png"))
    for _, o in summary.iterrows():
        m = meas[meas["station"] == o["station"]]
        if m.empty:
            continue
        # the local date of the overpass, with the UTC offset in force at that time
        date = pd.Timestamp(o["overpass_time_utc"]).tz_convert(_offset_near(m, o["overpass_time_utc"])).date()
        day = m[m["date_local"].astype(str) == date.isoformat()]
        d = daily[(daily["station"] == o["station"]) & (daily["date_local"].astype(str) == date.isoformat())]
        tag = _file_tag(o)
        if len(day) and len(d):
            files.append(plot_illumination(day, d.iloc[0], o, s, out / f"illumination_{tag}.png"))
        if len(pairs):
            files.append(plot_spectra(hyper, pairs, o, out / f"spectra_{tag}.png", s))
    return [f for f in files if f is not None]


def plot_folder(out_dir) -> list[Path]:
    """Make the plots again from the tables of an output folder."""
    out = Path(out_dir)
    path = out / RUN_SETTINGS
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: {out} is not an output folder of wisp-rrs process")
    run = json.loads(path.read_text(encoding="utf-8"))
    s, il = run["settings"], run["illumination"]
    settings = SimpleNamespace(window_min=s["window_min"], qwip_max=s["qwip_max"],
                               illum_window_min=il["overpass_window_min"], mape_max=il["mape_threshold"],
                               shift_min=il["shift_min"], exponent=il["exponent"])
    tables = {"measurements": read_table(out / TABLES["measurements"]),
              "daily": pd.read_csv(out / TABLES["daily"]),
              "hyperspectral": read_table(out / TABLES["hyperspectral"])}
    for name in ("pairs", "summary"):
        file = out / TABLES[name]
        tables[name] = read_table(file) if file.is_file() else pd.DataFrame()
    return plot_run(tables, out / "plots", settings)
