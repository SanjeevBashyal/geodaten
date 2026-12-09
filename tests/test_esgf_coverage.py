from __future__ import annotations

import gzip
from contextlib import nullcontext
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from urllib3.response import HTTPResponse

from geodaten.common.errors import CancelledError, ConfigurationError
from geodaten.common.models import BBox, DownloadRequest, OutputFormat, TimeRange
from geodaten.common.progress import CancellationToken
import geodaten.downloader.cmip6_esgf as esgf


def request(tmp_path):
    return DownloadRequest(
        dataset="cmip6_esgf", bbox=BBox(85, 26, 87, 28),
        variables=("pr", "tas", "tasmax", "tasmin"), time=TimeRange("2040-01-01", "2040-02-29"),
        output_format=OutputFormat.TIF, output_dir=tmp_path / "output", cache_dir=tmp_path / "cache",
        options={"model": "ACCESS-CM2", "experiment": ("historical", "ssp245", "ssp585")},
    )


def catalogue():
    rows = []
    for experiment in ("ssp245", "ssp585"):
        for variable in ("pr", "tas", "tasmax", "tasmin"):
            namespace = f"CMIP6.ScenarioMIP.CSIRO-ARCCSS.ACCESS-CM2.{experiment}.r1i1p1f1.day.{variable}.gn.v20210317"
            rows.append({
                "id": [namespace + "|primary.test"], "key": f"{experiment}/{variable}",
                "source_id": "ACCESS-CM2", "experiment_id": experiment, "member_id": "r1i1p1f1",
                "table_id": "day", "variable_id": variable, "grid_label": "gn",
            })
    frame = pd.DataFrame(rows)
    files = [asset(row, "22510101-23001231" if row["key"] in {"ssp585/pr", "ssp585/tas"} else "20150101-20641231") for row in rows]
    return SimpleNamespace(df=frame, search=lambda **_kwargs: catalogue(), _get_file_info=lambda **_kwargs: files)


def asset(row, period="20150101-20641231"):
    namespace = row["id"][0].split("|", 1)[0]
    filename = f"{row['variable_id']}_day_ACCESS-CM2_{row['experiment_id']}_r1i1p1f1_gn_{period}.nc"
    return {
        "key": row["key"], "path": namespace.replace(".", "/") + "/" + filename,
        "dataset_id": namespace + "|alternate.test", "checksum": "ab" * 32, "checksum_type": "SHA256", "size": 1234,
        "OPENDAP": ["https://alternate.test/" + filename],
    }


def prepare(monkeypatch, provider, cat):
    monkeypatch.setattr(provider, "_module", lambda: SimpleNamespace(ESGFCatalog=lambda: cat))
    monkeypatch.setattr(provider, "_settings", lambda *_args: nullcontext())
    monkeypatch.setattr(esgf, "stream_download", lambda *_args, **_kwargs: pytest.fail("No payload during planning"))


def test_saved_request_recovers_missing_files_during_plan_and_reuses_them(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    cat = catalogue()
    prepare(monkeypatch, provider, cat)
    searches = []
    cat.file_start, cat.file_end = "2040-01-01", "2040-02-29"
    get_files = cat._get_file_info

    def unfiltered_files(**kwargs):
        assert cat.file_start is None and cat.file_end is None
        return get_files(**kwargs)

    cat._get_file_info = unfiltered_files

    def pages(search, _progress, _cancel, _session):
        searches.append(search)
        row = next(row for row in cat.df.to_dict("records") if row["experiment_id"] == search["experiment_id"] and row["variable_id"] == search["variable_id"])
        valid = asset(row)
        wrong_version = {**valid, "dataset_id": valid["dataset_id"].replace("v20210317", "v20200101"), "path": str(valid["path"]).replace("v20210317", "v20200101")}
        wrong_grid = {**valid, "path": str(valid["path"]).replace("/gn/", "/gr/")}
        yield "alternate.test", [wrong_version, wrong_grid, valid, valid]

    monkeypatch.setattr(provider, "_index_file_pages", pages)
    item = request(tmp_path)
    plan = provider.plan(item)
    assert plan.details["experiments"] == ("ssp245", "ssp585")
    assert plan.details["source_files"] == 8
    assert (cat.file_start, cat.file_end) == ("2040-01-01", "2040-02-29")
    assert {(search["experiment_id"], search["variable_id"]) for search in searches} == {("ssp585", "pr"), ("ssp585", "tas")}
    assert any("historical" in warning for warning in plan.warnings)
    assert sum("Recovered" in warning for warning in plan.warnings) == 2
    discovery = provider._resolved[item.fingerprint][1]
    assert all("22510101" not in str(info["path"]) for info in discovery.files)
    cat._get_file_info = lambda **_kwargs: pytest.fail("File discovery must be reused")
    monkeypatch.setattr(provider, "_index_file_pages", lambda *_args: pytest.fail("Recovery must be reused"))
    opened = []

    def open_asset(info, variable, *_args):
        import xarray as xr
        opened.append(info["key"])
        return xr.Dataset({variable: (("time", "lat", "lon"), np.ones((1, 3, 3), "float32"))},
                          coords={"time": np.array(["2040-01-01"], dtype="datetime64[D]"), "lat": [26., 27., 28.], "lon": [85., 86., 87.]})

    monkeypatch.setattr(provider, "_open_asset", open_asset)
    iterator = provider.slices(item, tmp_path, lambda _e: None, CancellationToken())
    outputs = []
    for block in iterator:
        outputs.append((block.dimensions["experiment"], block.variable))
    assert len(opened) == 8
    assert set(outputs) == {(experiment, variable) for experiment in ("ssp245", "ssp585") for variable in item.variables}


def test_unrecoverable_coverage_fails_before_opening_any_source(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    cat = catalogue()
    prepare(monkeypatch, provider, cat)
    monkeypatch.setattr(provider, "_index_file_pages", lambda *_args: iter(()))
    monkeypatch.setattr(provider, "_open_asset", lambda *_args: pytest.fail("No source opening before complete preflight"))
    item = request(tmp_path)
    with pytest.raises(ConfigurationError, match=r"2040-01-01.*ssp585/pr.*ssp585/tas"):
        provider.plan(item)
    with pytest.raises(ConfigurationError, match="no climate data was downloaded"):
        next(provider.slices(item, tmp_path, lambda _e: None, CancellationToken()))
    plan = provider.plan(replace(item, allow_partial=True))
    assert any("partial coverage" in warning for warning in plan.warnings)


@pytest.mark.parametrize("name,start,end", [
    ("tas_22510101-23001231.nc", "2251-01-01", "2300-12-31"),
    ("tas_204001-204002.nc", "2040-01-01", "2040-02-99"),
    ("tas_2040-2041.nc", "2040-01-01", "2041-12-99"),
    ("tas_204001010000-204001022100.nc", "2040-01-01", "2040-01-02"),
    ("tas_20400230-20400330.nc", "2040-02-30", "2040-03-30"),
])
def test_file_date_bounds_support_months_subdaily_and_native_calendar_dates(name, start, end):
    assert esgf._file_dates({"path": name}) == (start, end)


@pytest.mark.parametrize("name", [
    "tas_20401301-20410101.nc", "tas_20400132-20400229.nc",
    "tas_20400201-20400101.nc", "tas_20401-20401231.nc",
])
def test_invalid_file_date_ranges_do_not_prove_coverage(name):
    assert esgf._file_dates({"path": name}) is None


@pytest.mark.parametrize("periods,complete", [
    (("20400101-20400131", "20400201-20400229"), True),
    (("20400101-20400130", "20400201-20400230"), True),
    (("204001-204001", "204002-204002"), True),
    (("20400101-20400114", "20400116-20400229"), False),
    (("20400102-20400229",), False),
    (("20400101-20400228",), False),
])
def test_file_coverage_detects_missing_boundaries_and_interior_gaps(periods, complete):
    files = [{"path": f"tas_{period}.nc"} for period in periods]
    assert esgf._covers_dates(files, "2040-01-01", "2040-02-29", static=False) == complete


def test_coverage_cancellation_never_becomes_a_partial_omission(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    cat = catalogue()
    prepare(monkeypatch, provider, cat)
    token = CancellationToken()

    def pages(*_args):
        token.cancel()
        yield "alternate.test", []

    monkeypatch.setattr(provider, "_index_file_pages", pages)
    discovery = provider._discover(request(tmp_path))
    with pytest.raises(CancelledError):
        provider._resolve_files(replace(request(tmp_path), allow_partial=True), discovery, cancel=token)


def test_gzip_dds_uses_streaming_instead_of_full_file_download(monkeypatch, tmp_path):
    import xarray as xr
    provider = esgf.Cmip6EsgfProvider()
    body = gzip.compress(b"Dataset { Float32 tas[time=1][lat=1][lon=1]; } source;")
    raw = HTTPResponse(body=BytesIO(body), headers={"Content-Encoding": "gzip"}, preload_content=False)

    class Response:
        def __enter__(self): return self
        def __exit__(self, *_args): raw.close()
        def raise_for_status(self): pass

    response = Response()
    response.raw = raw
    session = SimpleNamespace(get=lambda *_args, **_kwargs: response)
    monkeypatch.setattr(provider, "_open_stream", lambda _url: xr.Dataset({"tas": (("time", "lat", "lon"), np.ones((1, 1, 1))) }))
    monkeypatch.setattr(esgf, "stream_download", lambda *_args, **_kwargs: pytest.fail("Do not download the full file"))
    source = provider._open_asset({"path": "tas.nc", "OPENDAP": ["https://nci.test/tas.nc"], "HTTPServer": ["https://nci.test/full.nc"]},
                                  "tas", request(tmp_path), lambda _e: None, CancellationToken(), session)
    assert "tas" in source
    source.close()
