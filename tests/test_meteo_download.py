"""Tests of the meteo download. The answers of the services are recorded here: no test uses the network."""
import io
import urllib.error
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from wispstation_rrs.cli import main
from wispstation_rrs.io import meteo_download as md
from wispstation_rrs.io import meteo_for, read_l1_folder, read_meteo_csv
from wispstation_rrs.stations import STATIONS

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
GFN_FILE = EXAMPLES / "l1" / "L1B_Lake_Greifen_Sprectral_20220618_040005.nc"
TRS_FILE = EXAMPLES / "l1" / "WISPstation012_20250710_L1_SPEC.nc"
HOURS = [f"{h:02d}" for h in range(24)]

# Answer of the Open-Meteo archive for Greifensee on 2022-06-18, as received.
OPEN_METEO_ANSWER = {
    "latitude": 47.34622, "longitude": 8.690671, "utc_offset_seconds": 0, "timezone": "GMT", "elevation": 435.0,
    "hourly_units": {"time": "iso8601", "relative_humidity_2m": "%", "pressure_msl": "hPa"},
    "hourly": {
        "time": [f"2022-06-18T{h}:00" for h in HOURS],
        "relative_humidity_2m": [89, 91, 95, 96, 99, 89, 78, 65, 53, 41, 36, 34, 34, 37, 39, 42, 42, 44, 50, 57, 70,
                                 72, 83, 84],
        "pressure_msl": [1023.0, 1022.8, 1022.7, 1022.7, 1022.7, 1022.7, 1022.3, 1021.8, 1021.2, 1020.5, 1019.9,
                         1019.3, 1018.5, 1017.4, 1016.5, 1015.7, 1014.8, 1014.3, 1013.8, 1013.7, 1013.8, 1014.0,
                         1014.0, 1014.0]},
}

# Answers in the layout of the Alplakes API (metadata routes and point reanalysis). The values at
# 04:00, 06:00 and 08:00 are those of the paper processing in examples/meteo.csv.
ALPLAKES_METADATA = {
    "cosmo": [{"model": "VNXQ34", "description": "COSMO-1E reanalysis", "start_date": "2016-01-01",
               "end_date": "2024-07-31", "missing_dates": ["2019-03-02"]},
              {"model": "VNXZ32", "description": "COSMO-2E forecast", "start_date": "2020-01-01",
               "end_date": "2024-07-31", "missing_dates": []}],
    "icon": [{"model": "kenda-ch1", "description": "ICON-CH1 reanalysis", "start_date": "2024-08-01",
              "end_date": "2025-12-31", "missing_dates": []}],
}
RH_PAPER = {4: 77.52284241, 6: 69.77183533, 8: 57.6900444}
PMSL_PAPER_PA = {4: 102356.0, 6: 102328.0, 8: 102166.0}


def alplakes_point(day: str) -> dict:
    return {"time": [f"{day}T{h}:00:00+00:00" for h in HOURS], "lat": 47.3642, "lng": 8.6701,
            "distance": {"data": 478.2, "unit": "m", "description": "Distance from the requested point"},
            "variables": {
                "RELHUM_2M": {"description": "Relative humidity 2 m above ground", "unit": "%",
                              "data": [RH_PAPER.get(h, 60.0 + h) for h in range(24)]},
                "PMSL": {"description": "Pressure reduced to mean sea level", "unit": "Pa",
                         "data": [PMSL_PAPER_PA.get(h, 101900.0 + h) for h in range(24)]}}}


@pytest.fixture
def service(monkeypatch):
    """Stand-in for the services: records the addresses asked for and answers from the recorded data."""
    asked = []

    def get_json(url):
        asked.append(url)
        if url.startswith(md.OPEN_METEO_URL):
            return OPEN_METEO_ANSWER
        for route, items in ALPLAKES_METADATA.items():
            if url.endswith(f"/meteoswiss/{route}/metadata"):
                return items
        if "/point/reanalysis/" in url:
            first = url.split("/point/reanalysis/")[1].split("/")[1]
            return alplakes_point(f"{first[:4]}-{first[4:6]}-{first[6:]}")
        raise md.NotServed(url)

    monkeypatch.setattr(md, "_get_json", get_json)
    monkeypatch.delenv(md.ALPLAKES_URL_VARIABLE, raising=False)
    return asked


def test_days_and_runs():
    # a measurement half an hour before midnight takes its nearest hour from the next day
    assert md.needed_days(["2022-06-18T04:00:05Z", "2022-06-18T23:30:00Z"]) == [date(2022, 6, 18), date(2022, 6, 19)]
    assert md.needed_days(["2022-06-18T01:00:00Z"]) == [date(2022, 6, 17), date(2022, 6, 18)]
    days = [date(2022, 6, 1), date(2022, 6, 2), date(2022, 6, 3), date(2022, 6, 20)]
    assert md._date_runs(days, longest=31) == [(date(2022, 6, 1), date(2022, 6, 3)), (date(2022, 6, 20),) * 2]
    assert md._date_runs(days, longest=2) == [(date(2022, 6, 1), date(2022, 6, 2)), (date(2022, 6, 3),) * 2,
                                              (date(2022, 6, 20),) * 2]
    assert md._date_runs(days, longest=366, gap=30) == [(date(2022, 6, 1), date(2022, 6, 20))]


def test_open_meteo(service, tmp_path):
    table, notes = md.meteo_table(GFN_FILE, source="open-meteo")
    assert service == [f"{md.OPEN_METEO_URL}?latitude=47.36650&longitude=8.66483&start_date=2022-06-18"
                       "&end_date=2022-06-18&hourly=relative_humidity_2m%2Cpressure_msl&timezone=GMT"]
    assert list(table.columns) == md.COLUMNS and len(table) == 24
    assert (table["station"] == "GFN").all() and table["water_temperature_c"].isna().all()
    row = table[table["time_utc"] == pd.Timestamp("2022-06-18 10:00", tz="UTC")].iloc[0]
    assert row["rh_percent"] == 36 and row["pressure_hpa"] == 1019.9
    assert any("Open-Meteo" in line for line in notes) and notes[-1] == "GFN: grid point 47.346 N, 8.691 E, 435 m"

    # the file is the meteo input of the processing
    file = md.write_meteo_csv(table, tmp_path / "meteo.csv", notes)
    assert file.read_text(encoding="utf-8").startswith("# Meteorological inputs")
    (sp,) = read_l1_folder(GFN_FILE)
    m = meteo_for(sp, read_meteo_csv(file))
    assert (m["meteo_source"] == "csv").all()
    at_ten = m[m["time_utc"] == pd.Timestamp("2022-06-18 10:00:05.255028963", tz="UTC")].iloc[0]
    assert at_ten["rh_percent"] == 36 and at_ten["pressure_hpa"] == 1019.9
    assert at_ten["water_temperature_c"] == 20.0


def test_alplakes(service):
    table, notes = md.meteo_table(GFN_FILE, source="alplakes", api_url="https://alplakes.test/")
    assert service == ["https://alplakes.test/meteoswiss/cosmo/metadata",
                       "https://alplakes.test/meteoswiss/icon/metadata",
                       "https://alplakes.test/meteoswiss/cosmo/point/reanalysis/VNXQ34/20220618/20220618/"
                       "47.36650/8.66483?variables=RELHUM_2M&variables=PMSL"]
    assert len(table) == 24
    # relative humidity as given, pressure from Pa to hPa: the values of the paper processing
    paper = read_meteo_csv(EXAMPLES / "meteo.csv")
    paper = paper[paper["station"] == "GFN"]
    for hour in (4, 6, 8):
        t = pd.Timestamp(f"2022-06-18 {hour:02d}:00", tz="UTC")
        expected = paper[paper["time_utc"].dt.floor("h") == t].iloc[0]
        row = table[table["time_utc"] == t].iloc[0]
        assert row["rh_percent"] == pytest.approx(expected["rh_percent"])
        assert row["pressure_hpa"] == pytest.approx(expected["pressure_hpa"])
    assert notes[-1] == ("GFN: MeteoSwiss COSMO reanalysis VNXQ34, grid point 47.364 N, 8.670 E, "
                         "478 m from the station")
    assert any("Alplakes, Eawag (CC BY 4.0)" in line for line in notes)


def test_alplakes_product_follows_the_date(service, monkeypatch):
    """A date after the COSMO reanalysis is taken from the ICON reanalysis."""
    monkeypatch.setenv(md.ALPLAKES_URL_VARIABLE, "https://from-variable.test")
    trs = STATIONS["TRS012"]
    table, notes = md.alplakes(trs.lat, trs.lon, [date(2025, 7, 10), date(2025, 7, 11)])
    assert service[-1] == ("https://from-variable.test/meteoswiss/icon/point/reanalysis/kenda-ch1/20250710/20250711/"
                           "43.12306/12.12965?variables=RELHUM_2M&variables=PMSL")
    assert "ICON reanalysis kenda-ch1" in notes[0]
    # a date that the COSMO reanalysis lacks and a date before both products
    with pytest.raises(ValueError, match="holds no MeteoSwiss reanalysis for 2015-06-01, 2019-03-02"):
        md.alplakes(trs.lat, trs.lon, [date(2019, 3, 2), date(2015, 6, 1), date(2019, 3, 3)])


def test_alplakes_server_without_the_meteoswiss_routes(monkeypatch, tmp_path, capsys):
    """The public server answers 404: the message names the two ways out."""
    def get_json(url):
        raise md.NotServed(url)

    monkeypatch.setattr(md, "_get_json", get_json)
    monkeypatch.delenv(md.ALPLAKES_URL_VARIABLE, raising=False)
    with pytest.raises(ConnectionError, match="does not serve the MeteoSwiss data") as error:
        md.meteo_table(GFN_FILE)
    assert md.ALPLAKES_URL in str(error.value) and "--source open-meteo" in str(error.value)
    assert main(["meteo", str(GFN_FILE), "-o", str(tmp_path / "meteo.csv"), "--quiet"]) == 2
    assert capsys.readouterr().err.startswith("wisp-rrs: error: The Alplakes server")
    assert not (tmp_path / "meteo.csv").exists()


def test_pressure_unit():
    assert md._pressure_hpa({"unit": "Pa", "data": [102356.0, None]})[0] == pytest.approx(1023.56)
    assert md._pressure_hpa({"unit": "hPa", "data": [1023.56]}) == [1023.56]
    # without a unit the size of the values decides
    assert md._pressure_hpa({"data": [102356.0]})[0] == pytest.approx(1023.56)
    assert md._pressure_hpa({"data": [1023.56]}) == [1023.56]


def test_meteo_command(service, tmp_path, capsys):
    file = tmp_path / "sub" / "meteo.csv"
    assert main(["meteo", str(GFN_FILE), "-o", str(file), "--source", "open-meteo", "--quiet"]) == 0
    assert "24 hourly rows of 1 stations from open-meteo" in capsys.readouterr().out
    table = read_meteo_csv(file)
    assert set(table["station"]) == {"GFN"} and len(table) == 24
    # the recorded answer holds another day than the measurements of this file
    assert main(["meteo", str(TRS_FILE), "--source", "open-meteo", "--quiet"]) == 2
    assert "open-meteo gave no values for station TRS012 on 2025-07-10" in capsys.readouterr().err
    # a station that is not in the station table needs its coordinates
    assert main(["meteo", str(GFN_FILE), "--source", "open-meteo", "--station", "ABC", "--quiet"]) == 2
    assert "ABC" in capsys.readouterr().err


class _Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://service.test/x", code, "Bad Gateway", {}, io.BytesIO(body))


def test_download_tries_again(monkeypatch):
    monkeypatch.setattr(md.time, "sleep", lambda seconds: None)
    answers = [_http_error(502, b"busy"), urllib.error.URLError("timed out"), _Answer(b'{"ok": true}')]
    calls = []

    def urlopen(request, timeout):
        calls.append(request.get_header("User-agent"))
        answer = answers[len(calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(md.urllib.request, "urlopen", urlopen)
    assert md._get_json("https://service.test/x") == {"ok": True}
    assert len(calls) == 3 and calls[0].startswith("wispstation-rrs/")

    # a refused request is not repeated, and the reason of the service is reported
    calls.clear()
    answers[:] = [_http_error(400, b'{"error": true, "reason": "Latitude must be in range of -90 to 90"}')]
    with pytest.raises(ConnectionError, match="service.test failed: HTTP 400 Latitude must be in range"):
        md._get_json("https://service.test/x")
    assert len(calls) == 1

    calls.clear()
    answers[:] = [_http_error(404, b"")]
    with pytest.raises(md.NotServed):
        md._get_json("https://service.test/x")

    calls.clear()
    answers[:] = [_http_error(503, b"")] * 3
    with pytest.raises(ConnectionError, match="HTTP 503"):
        md._get_json("https://service.test/x")
    assert len(calls) == 3
