"""Tests of the batch processing, the output tables, the plots and the command line."""
import json
import subprocess
import sys
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import wispstation_rrs.batch as batch
from wispstation_rrs.batch import Settings, load_overpasses, process
from wispstation_rrs.cli import main
from wispstation_rrs import plots
from wispstation_rrs.plots import plot_folder
from wispstation_rrs.table import read_table
from wispstation_rrs.threec.base import failed_result
from wispstation_rrs.types import ThreeCResult

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples"
TRS = "WISPstation012_20250710_L1_SPEC.nc"
WAVELENGTHS = range(350, 901)
INPUTS = dict(products=EXAMPLES / "overpasses.txt", meteo=EXAMPLES / "meteo.csv", edmax=EXAMPLES / "edmax.csv")


def fitted(value=0.004):
    """Stand-in for a fit that returned: a flat spectrum and one parameter."""
    grid = np.arange(350.0, 901.0)
    flat = np.full(grid.size, value)
    return ThreeCResult(wavelength=grid, rrs=flat, rrs_model=flat, rrs_surface=flat, params={"C_chl": 1.0},
                        cost=0.0, success=True, message="stand-in", nfev=1)


def day_tasks(keys, day="GFN_20220618"):
    return [{"key": k, "day": day, "args": {"sza": k}} for k in keys]


@pytest.fixture(scope="module")
def l1(tmp_path_factory):
    folder = tmp_path_factory.mktemp("l1")
    shutil.copy(EXAMPLES / "l1" / TRS, folder / TRS)
    return folder


@pytest.fixture(scope="module")
def run(l1, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    s = Settings(fit="window", workers=1, progress=False)
    tables = process(l1, out, s, products=EXAMPLES / "overpasses.txt", meteo=EXAMPLES / "meteo.csv",
                     edmax=EXAMPLES / "edmax.csv")
    return out, tables


def test_outputs_written(run):
    out, tables = run
    for name in ("insitu_measurements.csv", "insitu_overpass_pairs.csv", "overpass_summary.csv",
                 "rrs_hyperspectral.csv", "illumination_daily.csv", "run_settings.json"):
        assert (out / name).is_file(), name
    settings = json.loads((out / "run_settings.json").read_text(encoding="utf-8"))
    assert settings["settings"]["threec"] == "jax" and settings["counts"]["fitted"] == 2
    assert settings["sensors"] == ["S2A", "S2B", "S2C", "S3A", "S3B"]
    plots = sorted(p.name for p in (out / "plots").iterdir())
    assert plots == ["ed560_TRS012.png", "illumination_TRS012_20250710T1000_S2A.png", "qwip_TRS012.png",
                     "spectra_TRS012_20250710T1000_S2A.png"]


def test_summary_and_pairs(run):
    out, tables = run
    s = read_table(out / "overpass_summary.csv")
    assert len(s) == 1 and s["tile"].item() == "T32TQN"
    o = s.iloc[0]
    assert o["platform"] == "S2A" and o["illum_decision"] == "retain"
    assert o["illum_mape_window"] == pytest.approx(0.49907432396665025, rel=1e-9)
    assert o["n_in_window"] == 2 and o["n_usable_in_window"] == 2 and o["matchup_usable"]
    assert o["usable_time_utc"] == pd.Timestamp("2025-07-10 10:00:05", tz="UTC")
    assert np.isfinite(o["rrs_B2"]) and np.isnan(o["rrs_B12"])
    p = read_table(out / "insitu_overpass_pairs.csv")
    assert len(p) == 8 and p["in_window"].sum() == 2
    assert p["is_closest"].sum() == 1 and p["is_closest_usable"].sum() == 1
    # measurements outside the window are listed but were not fitted
    outside = p[~p["in_window"]]
    assert not outside["insitu_usable"].any() and outside["reason"].str.contains("THREEC").all()
    assert (outside["threec_message"] == "not fitted: outside the matchup windows").all()
    assert p.loc[p["is_closest"], "rrs_S2A_B3"].item() == pytest.approx(o["rrs_B3"])


def test_rrs_as_paper_processing(run):
    """The JAX run with pvlib geometry and the example meteo values gives the archived Rrs."""
    out, tables = run
    h = read_table(out / "rrs_hyperspectral.csv").set_index("time_utc")
    ref = pd.read_csv(HERE / "data" / "threec_reference_trasimeno012_20250710.csv")
    for _, r in ref.iterrows():
        t = pd.Timestamp(r["time_utc"])
        if t not in h.index or not np.isfinite(h.loc[t, "rrs_500"]):
            continue
        a = h.loc[t, [f"rrs_{w}" for w in WAVELENGTHS]].to_numpy(float)
        b = r[[f"Rrs_{w}" for w in WAVELENGTHS]].to_numpy(float)
        assert np.max(np.abs(a - b)) < 1e-7


def test_measurement_table(run):
    out, tables = run
    m = read_table(out / "insitu_measurements.csv")
    assert len(m) == 45 and m["threec_fitted"].sum() == 2
    assert set(m["meteo_source"]) == {"csv"}
    assert m["insitu_usable"].sum() == 2
    assert {"qual_ok", "spectra_finite", "spectra_positive", "sza_ok", "threec_ok", "qwip_ok", "illumination_ok",
            "insitu_usable", "reason", "rrs_S3B_Oa08", "rrs_S2C_B8A"} <= set(m.columns)
    assert m["vza"].eq(45).all() and m["raa"].eq(135).all()


def test_resume_takes_the_cache(run, l1, monkeypatch):
    out, tables = run

    def fail(args):
        raise AssertionError("fit called although the result is in the cache")

    monkeypatch.setattr(batch, "fit_one", fail)
    again = process(l1, out, Settings(fit="window", workers=1, progress=False, plots=False),
                    products=EXAMPLES / "overpasses.txt", meteo=EXAMPLES / "meteo.csv", edmax=EXAMPLES / "edmax.csv")
    pd.testing.assert_frame_equal(again["hyperspectral"], tables["hyperspectral"])
    # parameter columns keep the order of the model
    assert list(again["measurements"].columns) == list(tables["measurements"].columns)


def test_plot_folder(run):
    out, _ = run
    shutil.rmtree(out / "plots")
    files = plot_folder(out)
    assert len(files) == 4 and all(f.is_file() for f in files)


def test_plots_leave_the_plotting_backend_alone():
    """A notebook that imports the package keeps its own backend: pyplot is not loaded."""
    code = "import sys, wispstation_rrs.plots; sys.exit('matplotlib.pyplot' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_plot_text_of_an_overpass_without_platform():
    """The platform of a times CSV may be empty: read back from the summary table it is NaN."""
    o = pd.Series({"station": "GFN", "overpass_time_utc": pd.Timestamp("2022-06-18 10:25:59", tz="UTC"),
                   "platform": np.nan})
    assert plots._file_tag(o) == "GFN_20220618T1025"
    assert plots._overpass_words(o["platform"], "12:25 local time") == "Overpass at 12:25 local time"
    o["platform"] = "S2B"
    assert plots._file_tag(o) == "GFN_20220618T1025_S2B"
    assert plots._overpass_words(o["platform"], "12:25 local time") == "Sentinel-2B overpass at 12:25 local time"
    o["platform"] = "drone flight 3"
    assert plots._file_tag(o) == "GFN_20220618T1025_drone_flight_3"


def test_plot_local_time_of_the_overpass():
    """The UTC offset is that of the measurement nearest the overpass, not of the first of the run."""
    times = pd.to_datetime(["2022-03-20 11:00", "2022-06-18 22:00"], utc=True)
    m = pd.DataFrame({"time_utc": times, "time_local": [t.tz_convert("Europe/Zurich").isoformat() for t in times]})
    overpass = pd.Timestamp("2022-06-18 22:30", tz="UTC")
    local = overpass.tz_convert(plots._offset_near(m, overpass))
    assert local.isoformat() == "2022-06-19T00:30:00+02:00"


def test_plots_follow_the_run_settings(run):
    s = plots._plot_settings(Settings(window_min=10, illum_window_min=30, mape_max=25))
    assert (s.window_min, s.illum_window_min, s.mape_max) == (10.0, 30.0, 25.0)
    out, tables = run
    o = tables["summary"].iloc[0]
    m = tables["measurements"]
    day = m[m["date_local"].astype(str) == "2025-07-10"]
    daily_row = tables["daily"].iloc[0]
    file = plots.plot_illumination(day, daily_row, o, s, out / "wide_window.png")
    assert file.is_file()
    file.unlink()
    with pytest.raises(FileNotFoundError, match="not an output folder"):
        plot_folder(out / "plots")


def test_without_overpasses(l1, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(batch, "fit_one", lambda args: calls.append(1) or failed_result("skipped"))
    tables = process(l1, tmp_path, Settings(workers=1, progress=False, plots=False))
    assert not (tmp_path / "insitu_overpass_pairs.csv").exists()
    m = tables["measurements"]
    # the stand-in fit raises nothing but returns no parameters, as a fit that raised
    assert len(calls) == (m["threec_message"] == "skipped").sum() > 0 and not m["threec_fitted"].any()
    assert m["illum_n_points"].max() >= 1 and not m["threec_ok"].any()


def test_pool_gives_the_in_process_result(l1, tmp_path):
    s = Settings(fit="window", workers=2, progress=False, plots=False, resume=False)
    tables = process(l1, tmp_path, s, products=EXAMPLES / "overpasses.txt", meteo=EXAMPLES / "meteo.csv")
    one = process(l1, tmp_path / "one", Settings(fit="window", workers=1, progress=False, plots=False),
                  products=EXAMPLES / "overpasses.txt", meteo=EXAMPLES / "meteo.csv")
    pd.testing.assert_frame_equal(tables["hyperspectral"], one["hyperspectral"])


def test_cli(l1, tmp_path, capsys):
    assert main(["overpasses", str(EXAMPLES / "overpasses.txt")]) == 0
    text = capsys.readouterr().out
    assert "S2B" in text and "2022-06-18T10:25:59+00:00" in text
    assert main(["overpasses", str(EXAMPLES / "overpasses.txt"), "-o", str(tmp_path / "ov.csv")]) == 0
    assert len(pd.read_csv(tmp_path / "ov.csv")) == 3
    rc = main(["process", str(l1), "-o", str(tmp_path / "out"), "--products", str(EXAMPLES / "overpasses.txt"),
               "--fit", "window", "--workers", "1", "--no-plots", "--quiet", "--sensors", "S2A"])
    assert rc == 0
    m = pd.read_csv(tmp_path / "out" / "insitu_measurements.csv")
    assert any(c.startswith("rrs_S2A_") for c in m.columns) and not any(c.startswith("rrs_S2B_") for c in m.columns)
    # no meteo file: defaults
    assert set(m["meteo_source"]) == {"default"} and m["rh_percent"].eq(60).all()


def test_load_overpasses_names_and_times(tmp_path):
    path = tmp_path / "times.csv"
    path.write_text("time_utc,platform\n2025-07-10T09:31:31Z,S3A\n")
    ov = load_overpasses(["S2A_MSIL1C_20250710T100051_N0511_R122_T32TQN_20250710T104327"], path)
    assert list(ov["platform"]) == ["S3A", "S2A"]


def test_cache_keeps_earlier_fits(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(batch, "fit_one", lambda args: calls.append(args["sza"]) or fitted())
    s = Settings(workers=1, progress=False)
    batch.run_fits(day_tasks(["a", "b", "c"]), s, cache_dir=tmp_path)
    batch.run_fits(day_tasks(["a", "d"]), s, cache_dir=tmp_path)
    stats = {}
    batch.run_fits(day_tasks(["a", "b", "c", "d"]), s, cache_dir=tmp_path, stats=stats)
    assert calls == ["a", "b", "c", "d"]
    assert stats == {"cached": 4, "fitted": 0}


def test_failed_fit_is_tried_again(tmp_path, monkeypatch):
    calls = []

    def fit(args):
        calls.append(args["sza"])
        return failed_result("ValueError: out of range") if args["sza"] == "b" else fitted()

    monkeypatch.setattr(batch, "fit_one", fit)
    s = Settings(workers=1, progress=False)
    first = batch.run_fits(day_tasks(["a", "b", "c"]), s, cache_dir=tmp_path)
    again = batch.run_fits(day_tasks(["a", "b", "c"]), s, cache_dir=tmp_path)
    assert calls == ["a", "b", "c", "b"]
    # the failed fit has no parameters in either run, so it is not counted as fitted
    assert first["b"].params == {} and again["b"].params == {} and again["a"].params == {"C_chl": 1.0}


def test_cache_of_an_earlier_version(tmp_path):
    """Earlier versions stored a fit that raised as a row of NaN parameters next to the fitted ones."""
    path = tmp_path / "GFN_20220618.npz"
    batch._save_cache(path, ["a", "b"], [fitted(), failed_result("ValueError: out of range")])
    loaded = batch._load_cache(path)
    assert loaded["a"].params == {"C_chl": 1.0} and loaded["b"].params == {}
    assert loaded["b"].message == "ValueError: out of range"


@pytest.mark.parametrize("content", [b"", b"PK\x03\x04 not a complete archive"])
def test_damaged_cache_file_is_fitted_again(tmp_path, monkeypatch, content):
    (tmp_path / "GFN_20220618.npz").write_bytes(content)
    calls = []
    monkeypatch.setattr(batch, "fit_one", lambda args: calls.append(args["sza"]) or fitted())
    s = Settings(workers=1, progress=False)
    batch.run_fits(day_tasks(["a", "b"]), s, cache_dir=tmp_path)
    batch.run_fits(day_tasks(["a", "b"]), s, cache_dir=tmp_path)
    assert calls == ["a", "b"]


def test_interrupted_run_keeps_the_finished_fits(tmp_path, monkeypatch):
    calls = []

    def fit(args):
        if args["sza"] == "c" and "c" not in calls:
            calls.append("c")
            raise KeyboardInterrupt
        calls.append(args["sza"])
        return fitted()

    monkeypatch.setattr(batch, "fit_one", fit)
    s = Settings(workers=1, progress=False)
    with pytest.raises(KeyboardInterrupt):
        batch.run_fits(day_tasks(["a", "b", "c", "d"]), s, cache_dir=tmp_path)
    batch.run_fits(day_tasks(["a", "b", "c", "d"]), s, cache_dir=tmp_path)
    # a and b were finished before the interrupt and are not fitted a second time
    assert calls == ["a", "b", "c", "c", "d"]


def test_fit_window_needs_overpasses(l1, tmp_path):
    with pytest.raises(ValueError, match="needs overpass times"):
        process(l1, tmp_path / "out", Settings(fit="window", workers=1, progress=False))
    assert not (tmp_path / "out").exists()


def test_overpass_without_a_measurement_near_it(l1, tmp_path):
    """An overpass in the night pairs with no measurement: nothing is fitted and the run says so."""
    times = tmp_path / "times.csv"
    times.write_text("time_utc,platform\n2025-07-11T01:00:00Z,S3A\n")
    s = Settings(fit="window", workers=1, progress=False, plots=False)
    with pytest.warns(UserWarning, match="1 overpasses were read, but none"):
        tables = process(l1, tmp_path / "out", s, times=times, edmax=EXAMPLES / "edmax.csv")
    m = tables["measurements"]
    assert not m["threec_fitted"].any() and tables["pairs"].empty and tables["summary"].empty
    assert set(m.loc[m["l1_ok"], "threec_message"]) <= {"not fitted: outside the matchup windows",
                                                        "not fitted: sun below the horizon"}


def test_settings_are_checked_before_the_fits(l1, tmp_path, monkeypatch):
    def fail(args):
        raise AssertionError("a fit ran before the settings were checked")

    monkeypatch.setattr(batch, "fit_one", fail)
    common = dict(workers=1, progress=False, plots=False)
    with pytest.raises(ValueError, match="Unknown sensor"):
        process(l1, tmp_path / "a", Settings(sensors=("S9Z",), **common))
    with pytest.raises(ValueError, match="Unknown 3C implementation"):
        process(l1, tmp_path / "b", Settings(threec="4c", **common))
    with pytest.raises(ValueError, match="min_coverage"):
        process(l1, tmp_path / "c", Settings(min_coverage=99, **common))
    with pytest.raises(FileNotFoundError, match="No such file or folder"):
        process(l1, tmp_path / "d", Settings(**common), products="overpases.txt")
    assert not any((tmp_path / name).exists() for name in "abcd")


def test_tables_of_an_earlier_run_are_removed(l1, tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "fit_one", lambda args: fitted())
    s = Settings(workers=1, progress=False, plots=False)
    process(l1, tmp_path, s, **INPUTS)
    assert (tmp_path / "insitu_overpass_pairs.csv").is_file() and (tmp_path / "overpass_summary.csv").is_file()
    process(l1, tmp_path, s, meteo=INPUTS["meteo"], edmax=INPUTS["edmax"])
    assert not (tmp_path / "insitu_overpass_pairs.csv").exists() and not (tmp_path / "overpass_summary.csv").exists()
    assert (tmp_path / "insitu_measurements.csv").is_file()


def test_run_settings_report(run):
    out, _ = run
    settings = json.loads((out / "run_settings.json").read_text(encoding="utf-8"))
    assert settings["counts"]["overpasses_read"] == 3 and settings["counts"]["fits_from_cache"] in (0, 2)
    assert set(settings["versions"]) == {"numpy", "scipy", "pandas", "pvlib", "lmfit", "jax", "jaxlib"}
    assert settings["versions"]["jax"].startswith("0.4")
    assert settings["read"]["TRS012"] == {"skipped_files": {}, "n_duplicates_dropped": 0,
                                          "n_invalid_times_dropped": 0, "n_masked_values": 0}
    assert settings["illumination"]["extend_before"] is True


def test_edmax_command(tmp_path, monkeypatch, capsys):
    """The EdMax table of the command equals the EdMax of a run on the same files, and a run reads it back."""
    monkeypatch.setattr(batch, "fit_one", lambda args: fitted())
    s = Settings(workers=1, progress=False, plots=False)
    daily = process(EXAMPLES / "l1", tmp_path / "a", s)["daily"]
    # the Lake Geneva day has no measurement within 15 min of solar noon: one day alone gives no EdMax
    assert list(daily["station"]) == ["GFN", "LXP", "TRS012"]
    assert list(daily["ed_max_source"]) == ["noon", "", "noon"]
    file = tmp_path / "tables" / "edmax.csv"
    assert main(["edmax", str(EXAMPLES / "l1"), "-o", str(file), "--quiet"]) == 0
    assert "3 dates of 3 stations, 2 with EdMax" in capsys.readouterr().out
    table = pd.read_csv(file)
    assert list(table.columns) == ["station", "date_local", "ed_max", "ed_max_source", "n_noon_samples",
                                   "n_noon_days"]
    assert list(table["station"]) == list(daily["station"])
    assert list(table["date_local"]) == [str(d) for d in daily["date_local"]]
    np.testing.assert_allclose(table["ed_max"], daily["ed_max"], rtol=1e-11, equal_nan=True)
    assert list(table["n_noon_samples"]) == list(daily["n_noon_samples"]) == [2, 0, 2]
    again = process(EXAMPLES / "l1", tmp_path / "b", s, edmax=file)["daily"]
    assert list(again["ed_max_source"]) == ["table", "", "table"]
    np.testing.assert_allclose(again["ed_max"], daily["ed_max"], rtol=1e-11, equal_nan=True)


def test_fixed_edmax_window_setting(l1, tmp_path, monkeypatch):
    assert Settings().illumination().extend_before is True
    assert Settings(fixed_edmax_window=True).illumination().extend_before is False
    monkeypatch.setattr(batch, "fit_one", lambda args: fitted())
    out = tmp_path / "out"
    assert main(["process", str(l1), "-o", str(out), "--fixed-edmax-window", "--workers", "1", "--no-plots",
                 "--quiet"]) == 0
    run = json.loads((out / "run_settings.json").read_text(encoding="utf-8"))
    assert run["settings"]["fixed_edmax_window"] is True and run["illumination"]["extend_before"] is False


def test_cli_reports_an_input_error_in_one_line(l1, tmp_path, capsys):
    args = ["process", str(l1), "-o", str(tmp_path / "out"), "--sensors", "S9Z", "--no-plots", "--quiet"]
    assert main(args) == 2
    err = capsys.readouterr().err
    assert err.startswith("wisp-rrs: error: Unknown sensor") and "Traceback" not in err
    with pytest.raises(ValueError, match="Unknown sensor"):
        main(["--debug", *args])
    assert main(["process", str(l1), "-o", str(tmp_path / "out"), "--products", "overpases.txt"]) == 2
    assert "No such file or folder" in capsys.readouterr().err
    # --tiles describes a new station and is not accepted on its own
    with pytest.raises(SystemExit):
        main(["process", str(l1), "--tiles", "T32TQN"])
    new_station = ["--station", "ABC", "--lat", "43.1", "--lon", "12.1", "--timezone", "Mars/Base"]
    assert main(["process", str(l1), *new_station]) == 2
    assert "Unknown time zone" in capsys.readouterr().err


def test_illumination_window_apart_from_matchup_window(l1, tmp_path):
    common = dict(products=EXAMPLES / "overpasses.txt", meteo=EXAMPLES / "meteo.csv", edmax=EXAMPLES / "edmax.csv")
    wide = process(l1, tmp_path / "a", Settings(fit="window", window_min=30, workers=1, progress=False, plots=False),
                   **common)
    o = wide["summary"].iloc[0]
    assert o["n_in_window"] == 4
    assert o["illum_n_points_window"] == 2
    assert o["illum_mape_window"] == pytest.approx(0.49907432396665025, rel=1e-9)


def test_cli_new_station(l1, tmp_path):
    folder = tmp_path / "l1"
    folder.mkdir()
    shutil.copy(l1 / TRS, folder / "WISPstation077_20250710_L1_SPEC.nc")
    rc = main(["process", str(folder), "-o", str(tmp_path / "out"), "--station", "TRS077", "--lat", "43.123064",
               "--lon", "12.129649", "--altitude", "258", "--timezone", "Europe/Rome", "--tiles", "T32TQN",
               "--products", str(EXAMPLES / "overpasses.txt"), "--fit", "window", "--workers", "1", "--no-plots",
               "--quiet"])
    assert rc == 0
    s = pd.read_csv(tmp_path / "out" / "overpass_summary.csv")
    assert list(s["station"]) == ["TRS077"] and s["matchup_usable"].item()
    with pytest.raises(SystemExit):
        main(["process", str(folder), "--lat", "43.1", "--lon", "12.1"])
