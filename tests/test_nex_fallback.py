from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from xml.sax.saxutils import escape

import numpy as np
import pytest
import rasterio
import requests
from netCDF4 import Dataset

from geodaten.common.errors import CancelledError, ConfigurationError, DownloadError
from geodaten.common.models import BBox, DownloadRequest, OutputFormat, TimeRange
from geodaten.common.progress import CancellationToken, null_progress
from geodaten.downloader import nex_gddp_cmip6 as nex


def asset(year=2015, version="v2.0", **kwargs):
    name = f"pr_day_ACCESS-CM2_ssp585_r1i1p1f1_gn_{year}_{version}.nc"
    return nex.NexAsset("ACCESS-CM2", "ssp585", "r1i1p1f1", "pr", year, "gn",
                        f"AMES/NEX/GDDP-CMIP6/ACCESS-CM2/ssp585/r1i1p1f1/pr/{name}", version, **kwargs)


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    monkeypatch.setattr(nex, "sleep", lambda _delay: None)


def request(tmp_path, start="2015-01-03", end="2015-01-04", stride=1, allow_full_download=False, **kwargs):
    return DownloadRequest("nex_gddp_cmip6", BBox(85, 26, 87, 28), ("pr",), OutputFormat.TIF,
                           tmp_path / "output", TimeRange(start, end),
                           options={"scenario": ("ssp585",), "horizontal_stride": stride,
                                    "allow_full_download": allow_full_download},
                           cache_dir=tmp_path / "cache", **kwargs)


def source_file(path, year=2015, days=5, calendar="standard", version="2.0"):
    with Dataset(path, "w") as dataset:
        for dim, size in (("time", days), ("lat", 8), ("lon", 8)):
            dataset.createDimension(dim, size)
        time = dataset.createVariable("time", "f8", ("time",))
        time.units = f"days since {year}-01-01 00:00:00"
        time.calendar = calendar
        time[:] = np.arange(days) + 0.5
        lat = dataset.createVariable("lat", "f8", ("lat",))
        lat.units = "degrees_north"
        lat[:] = np.arange(26.125, 28, .25)
        lon = dataset.createVariable("lon", "f8", ("lon",))
        lon.units = "degrees_east"
        lon[:] = np.arange(85.125, 87, .25)
        pr = dataset.createVariable("pr", "f4", ("time", "lat", "lon"))
        pr.units = "kg m-2 s-1"
        pr[:] = np.arange(1, days + 1)[:, None, None] * np.ones((1, 8, 8))
        dataset.setncatts({"version": version, "source_id": "ACCESS-CM2", "experiment_id": "ssp585",
                          "variant_label": "r1i1p1f1", "grid_label": "gn"})
    return path


def subset_file(path, job):
    days = (job.end - job.start).days + 1
    source_file(path, job.start.year, days)
    offset = (job.start - date(job.start.year, 1, 1)).days
    with Dataset(path, "a") as dataset:
        dataset.variables["time"][:] = np.arange(days) + offset + .5
        dataset.variables["pr"][:] = (np.arange(days) + offset + 1)[:, None, None] * np.ones((1, 8, 8))
    return path


class Response:
    def __init__(self, content=b"", *, status=200, headers=None):
        self.content, self.status_code, self.headers = content, status, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def iter_content(self, chunk_size):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class S3Session:
    def __init__(self, payload, etag=None):
        self.payload = payload
        self.etag = etag or hashlib.md5(payload).hexdigest()
        self.gets = 0

    def head(self, url, **kwargs):
        return Response(headers={"Content-Length": str(len(self.payload)), "ETag": f'"{self.etag}"'})

    def get(self, url, **kwargs):
        assert kwargs["headers"]["If-Match"] == f'"{self.etag}"'
        self.gets += 1
        return Response(self.payload)


def test_full_source_preserves_midyear_band_numbers(tmp_path):
    path = source_file(tmp_path / "source.nc")
    job = nex.NexSubsetJob(asset(), date(2015, 1, 3), date(2015, 1, 4))
    bands, times, attrs = nex.validate_nex_source(path, job, full_source=True)
    assert bands == (3, 4)
    assert [time.day for time in times] == [3, 4]
    assert attrs["units"] == "kg m-2 s-1"


@pytest.mark.parametrize("change, message", [
    ({"version": "1.1"}, "version"),
    ({"experiment_id": "ssp245"}, "experiment_id"),
    ({"source_id": "OTHER"}, "source_id"),
    ({"grid_label": "gr1"}, "grid_label"),
])
def test_full_source_rejects_identity_changes(tmp_path, change, message):
    path = source_file(tmp_path / "source.nc")
    with Dataset(path, "a") as dataset:
        dataset.setncatts(change)
    with pytest.raises(DownloadError, match=message):
        nex.validate_nex_source(path, nex.NexSubsetJob(asset(), date(2015, 1, 1), date(2015, 1, 5)), full_source=True)


@pytest.mark.parametrize("calendar, year, days", [("standard", 2016, 366), ("noleap", 2016, 365)])
def test_full_source_validates_native_calendar(tmp_path, calendar, year, days):
    path = source_file(tmp_path / "source.nc", year, days, calendar)
    bands, times, _ = nex.validate_nex_source(path, nex.NexSubsetJob(asset(year), date(year, 1, 1), date(year, 12, 31)), full_source=True)
    assert len(bands) == len(times) == days


def test_full_source_rejects_incomplete_or_duplicate_time(tmp_path):
    path = source_file(tmp_path / "source.nc")
    job = nex.NexSubsetJob(asset(), date(2015, 1, 1), date(2015, 1, 6))
    with pytest.raises(DownloadError, match="incomplete"):
        nex.validate_nex_source(path, job, full_source=True)
    assert len(nex.validate_nex_source(path, job, full_source=True, allow_partial=True)[0]) == 5
    with Dataset(path, "a") as dataset:
        dataset.variables["time"][2] = 1.5
    with pytest.raises(DownloadError, match="duplicate"):
        nex.validate_nex_source(path, job, full_source=True, allow_partial=True)


@pytest.mark.parametrize("value, message", [(0, "12:00:00"), (365.5, "outside the selected year")])
def test_full_source_rejects_wrong_hour_or_year(tmp_path, value, message):
    path = source_file(tmp_path / "source.nc")
    with Dataset(path, "a") as dataset:
        dataset.variables["time"][0] = value
    with pytest.raises(DownloadError, match=message):
        nex.validate_nex_source(path, nex.NexSubsetJob(asset(), date(2015, 1, 1), date(2015, 1, 5)), full_source=True)


def test_versions_are_numeric_and_exact_mapping_rejects_wrong_names():
    jobs = nex.subset_jobs((asset(version="v2.0"), asset(version="v10.0")), date(2015, 1, 1), date(2015, 1, 2))
    assert jobs[0].asset.version == "v10.0"
    assert nex.aws_key(asset()).endswith("pr_day_ACCESS-CM2_ssp585_r1i1p1f1_gn_2015_v2.0.nc")
    with pytest.raises(DownloadError, match="file/version"):
        nex.aws_key(replace(asset(), url_path="pr_day_OTHER_ssp585_r1i1p1f1_gn_2015_v2.0.nc"))


def test_aws_discovery_paginates_and_does_not_substitute_legacy():
    pages = []
    for selected, token in (([asset(version="v1.1"), asset()], "next"), ([asset(2016)], "")):
        contents = "".join(f"<Contents><Key>{nex.aws_key(item)}</Key><Size>42</Size>"
                           f"<ETag>{escape(chr(34) + 'abc' + chr(34))}</ETag></Contents>" for item in selected)
        pages.append(Response(f"<ListBucketResult>{contents}<IsTruncated>{str(bool(token)).lower()}</IsTruncated>"
                              f"<NextContinuationToken>{token}</NextContinuationToken></ListBucketResult>".encode()))

    class Session:
        def get(self, url, **kwargs):
            if len(pages) == 1:
                assert kwargs["params"]["continuation-token"] == "next"
            return pages.pop(0)

    assets = nex.NexGddpProvider()._aws_assets("ACCESS-CM2", "ssp585", "r1i1p1f1", "pr", Session())
    assert [(item.year, item.version, item.backend, item.etag) for item in assets] == [
        (2015, "v2.0", "aws", "abc"), (2016, "v2.0", "aws", "abc")]
    with pytest.raises(DownloadError, match="2017"):
        nex.subset_jobs(assets, date(2015, 1, 1), date(2017, 1, 1))


def test_plan_falls_back_to_aws_and_reuses_resolution_for_download(tmp_path, monkeypatch):
    provider = nex.NexGddpProvider()
    calls = []

    def fail(_request):
        raise DownloadError("HTTP 500")

    def fallback(_request):
        calls.append(True)
        return (nex.NexSubsetJob(asset(2100, backend="aws"), date(2100, 1, 1), date(2100, 12, 31)),), ()

    monkeypatch.setattr(provider, "_discover_thredds", fail)
    monkeypatch.setattr(provider, "_discover_aws", fallback)
    item = request(tmp_path, "2100", "latest")
    plan = provider.plan(item)
    assert plan.details["assets"][0]["backend"] == "aws"
    assert any("HTTP 500" in warning for warning in plan.warnings)
    provider._resolution(item)
    assert len(calls) == 1
    provider.plan(item)
    assert len(calls) == 2  # Literal latest refreshes each new plan, not each execution phase.


def test_source_cache_reused_and_corruption_replaced(tmp_path):
    payload = source_file(tmp_path / "fixture.nc").read_bytes()
    session = S3Session(payload)
    provider = nex.NexGddpProvider()
    item = request(tmp_path, allow_full_download=True)
    path = provider._aws_source(asset(), item, session, null_progress, CancellationToken())
    assert path.read_bytes() == payload
    assert provider._aws_source(asset(), request(tmp_path), session, null_progress, CancellationToken()) == path
    assert session.gets == 1
    path.write_bytes(b"corrupt")
    provider._aws_source(asset(), item, session, null_progress, CancellationToken())
    assert path.read_bytes() == payload
    assert session.gets == 2


@pytest.mark.parametrize("problem, message", [("md5", "MD5"), ("size", "Size mismatch"), ("version", "version"), ("cancel", "cancelled")])
def test_failed_source_is_never_published(tmp_path, problem, message):
    session = S3Session(source_file(tmp_path / "fixture.nc", version="1.1" if problem == "version" else "2.0").read_bytes(),
                        etag="0" * 32 if problem == "md5" else None)
    if problem == "size":
        original = session.get
        session.get = lambda *args, **kwargs: Response(original(*args, **kwargs).content[:-1])
    provider = nex.NexGddpProvider()
    token = CancellationToken()

    def progress(event):
        if problem == "cancel" and event.bytes_done:
            token.cancel()

    with pytest.raises(CancelledError if problem == "cancel" else DownloadError, match=message):
        provider._aws_source(asset(), request(tmp_path, allow_full_download=True), session, progress, token)
    assert not list((tmp_path / "cache").rglob("*.nc"))
    assert not list((tmp_path / "cache").rglob("*.part"))


def test_planned_aws_object_change_fails_before_download(tmp_path):
    session = S3Session(b"changed")
    with pytest.raises(DownloadError, match="changed"):
        nex.NexGddpProvider()._aws_source(asset(etag="old", size=7), request(tmp_path), session, null_progress, CancellationToken())
    assert session.gets == 0


def test_missing_exact_aws_version_never_downloads_another(tmp_path):
    session = S3Session(b"")
    session.head = lambda *_args, **_kwargs: Response(status=404)
    with pytest.raises(DownloadError, match="no older version was substituted"):
        nex.NexGddpProvider()._aws_source(asset(), request(tmp_path), session, null_progress, CancellationToken())
    assert session.gets == 0


@pytest.mark.parametrize("status, content, message", [(500, b"", "HTTP 500"), (200, b"<html>Error</html>", "non-NetCDF")])
def test_ncss_failure_reports_status_and_never_publishes_invalid_file(tmp_path, status, content, message):
    session = S3Session(b"")
    session.get = lambda *_args, **_kwargs: Response(content, status=status)
    path = tmp_path / "subset.nc"
    with pytest.raises(DownloadError, match=message):
        nex.NexGddpProvider._download("https://example.test/subset", path, session, null_progress, CancellationToken())
    assert not path.exists()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("first_ncss_success", [False, True])
@pytest.mark.parametrize("stride, size", [(1, 8), (2, 4)])
def test_slices_fail_over_once_preserve_dates_extent_and_cache(tmp_path, monkeypatch, stride, size, first_ncss_success):
    provider = nex.NexGddpProvider()
    item = request(tmp_path, "2015-12-31", "2016-01-02", stride, allow_full_download=True)
    sources = {year: source_file(tmp_path / f"source-{year}.nc", year, days) for year, days in ((2015, 365), (2016, 366))}
    jobs = nex.subset_jobs(tuple(asset(year) for year in sources), date(2015, 12, 31), date(2016, 1, 2))
    monkeypatch.setattr(provider, "_resolution", lambda _request: (jobs, ()))
    calls = []

    def fail(*args):
        assert args[2].get_adapter(nex.THREDDS_ROOT).max_retries.total == 0
        assert not args[2].get_adapter(nex.THREDDS_ROOT).max_retries.raise_on_status
        calls.append(True)
        assert "horizStride=1" in args[0]
        if first_ncss_success and len(calls) == 1:
            path = source_file(args[1], 2015, 1)
            with Dataset(path, "a") as dataset:
                dataset.variables["time"][:] = [364.5]
                dataset.variables["pr"][:] = 365
            return path
        raise DownloadError("NCSS subset download failed (HTTP 500)")

    monkeypatch.setattr(provider, "_download", fail)
    monkeypatch.setattr(provider, "_aws_source", lambda selected, *_args: sources[selected.year])
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    received = []
    for selected in provider.slices(item, workspace, null_progress, CancellationToken()):
        with rasterio.open(selected.source) as raster:
            assert raster.shape == (size, size)
            assert tuple(raster.bounds) == (85, 26, 87, 28)
            assert raster.crs.to_epsg() == 4326
            received.append((selected.time.year, selected.band, float(raster.read(selected.band)[0, 0])))
    assert received == [(2015, 1 if first_ncss_success else 365, 365.0), (2016, 1, 1.0), (2016, 2, 2.0)]
    assert len(calls) == (5 if first_ncss_success else 8)
    assert all(path.exists() for path in sources.values())
    assert not list(workspace.iterdir())


def test_ncss_success_does_not_use_aws(tmp_path, monkeypatch):
    provider = nex.NexGddpProvider()
    item = request(tmp_path, "2015-01-01", "2015-01-05")
    job = nex.NexSubsetJob(asset(), date(2015, 1, 1), date(2015, 1, 5))
    monkeypatch.setattr(provider, "_resolution", lambda _request: ((job,), ()))
    monkeypatch.setattr(provider, "_download", lambda _url, destination, *_args: source_file(destination))
    monkeypatch.setattr(provider, "_aws_source", lambda *_args: pytest.fail("AWS should not be used"))
    assert len(list(provider.slices(item, tmp_path, null_progress, CancellationToken()))) == 5


def test_cancelled_ncss_does_not_trigger_large_fallback(tmp_path, monkeypatch):
    provider = nex.NexGddpProvider()
    job = nex.NexSubsetJob(asset(), date(2015, 1, 3), date(2015, 1, 4))
    monkeypatch.setattr(provider, "_resolution", lambda _request: ((job,), ()))

    def cancelled(*_args):
        raise CancelledError("Download cancelled")

    monkeypatch.setattr(provider, "_download", cancelled)
    monkeypatch.setattr(provider, "_aws_source", lambda *_args: pytest.fail("Cancellation must not trigger fallback"))
    with pytest.raises(CancelledError):
        list(provider.slices(request(tmp_path), tmp_path, null_progress, CancellationToken()))


def test_full_year_query_uses_time_all_and_preserves_spatial_bounds(tmp_path):
    job = nex.NexSubsetJob(asset(), date(2015, 1, 1), date(2015, 12, 31))
    query = parse_qs(urlparse(nex.ncss_query_url(job, request(tmp_path), accept="netcdf3")).query)
    assert query["time"] == ["all"] and query["accept"] == ["netcdf3"]
    assert not {"time_start", "time_end"} & query.keys()
    assert [query[key][0] for key in ("west", "south", "east", "north")] == ["85", "26", "87", "28"]
    query = parse_qs(urlparse(nex.ncss_query_url(replace(job, start=date(2015, 2, 1)), request(tmp_path))).query)
    assert "time" not in query and query["time_start"] == ["2015-02-01T12:00:00Z"]


@pytest.mark.parametrize("value", ["false", "true", 1, None])
def test_global_opt_in_requires_an_actual_boolean(tmp_path, value):
    with pytest.raises(ConfigurationError, match="true or false"):
        nex.NexGddpProvider().validate(request(tmp_path, allow_full_download=value))


def test_global_download_is_blocked_by_default_even_with_invalid_cache(tmp_path):
    session = S3Session(source_file(tmp_path / "fixture.nc").read_bytes())
    provider = nex.NexGddpProvider()
    path = provider._source_path(asset(), request(tmp_path))
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupt")
    with pytest.raises(DownloadError, match="full-global downloads are disabled"):
        provider._aws_source(asset(), request(tmp_path), session, null_progress, CancellationToken())
    assert session.gets == 0
    assert path.read_bytes() == b"corrupt"


@pytest.mark.parametrize("status, body, retryable, can_split", [
    (500, b'StorageExceptionNotActive: "datasetTracker_1" is not active', True, False),
    (500, b"Internal error", True, False),
    (413, b"", False, True),
    (400, b"NCSS response too large", False, True),
    (404, b"Not found", False, False),
    (406, b"Unsupported format", True, False),
    (504, b"Gateway timeout", True, True),
])
def test_ncss_error_classification(tmp_path, status, body, retryable, can_split):
    session = S3Session(b"")
    session.get = lambda *_args, **_kwargs: Response(body, status=status)
    with pytest.raises(nex._NcssError) as raised:
        nex.NexGddpProvider._download("https://example.test/subset", tmp_path / "subset.nc", session, null_progress, CancellationToken())
    assert raised.value.retryable == retryable
    assert raised.value.can_split == can_split


@pytest.mark.parametrize("error", [requests.ReadTimeout("Read timed out"), requests.ConnectionError("Read timed out")])
def test_ncss_transport_timeout_can_split(tmp_path, error):
    session = S3Session(b"")

    def fail(*_args, **_kwargs):
        raise error

    session.get = fail
    with pytest.raises(nex._NcssError) as raised:
        nex.NexGddpProvider._download("https://example.test/subset", tmp_path / "subset.nc", session, null_progress, CancellationToken())
    assert raised.value.retryable and raised.value.can_split


def test_ncss_compressed_response_length_is_not_compared_to_decoded_size(tmp_path):
    payload = source_file(tmp_path / "fixture.nc").read_bytes()
    session = S3Session(b"")
    session.get = lambda *_args, **_kwargs: Response(payload, headers={"Content-Encoding": "gzip", "Content-Length": "10"})
    path = tmp_path / "subset.nc"
    nex.NexGddpProvider._download("https://example.test/subset", path, session, null_progress, CancellationToken())
    assert path.read_bytes() == payload


def test_ncss_retries_formats_with_bounded_backoff(tmp_path, monkeypatch):
    provider = nex.NexGddpProvider()
    job = nex.NexSubsetJob(asset(), date(2015, 1, 3), date(2015, 1, 4))
    formats, delays = [], []
    monkeypatch.setattr(nex, "sleep", delays.append)

    def download(url, destination, *_args):
        formats.append(parse_qs(urlparse(url).query)["accept"][0])
        if len(formats) < 4:
            raise nex._NcssError("NCSS HTTP 500", retryable=True)
        return subset_file(destination, job)

    monkeypatch.setattr(provider, "_download", download)
    bands, times, _ = provider._ncss_subset(job, request(tmp_path), tmp_path / "subset.nc", None, null_progress, CancellationToken())
    assert formats == ["netcdf4", "netcdf3", "netcdf4", "netcdf3"]
    assert sum(delays) == pytest.approx(7)
    assert bands == (1, 2) and [time.day for time in times] == [3, 4]


def test_cancellation_during_retry_stops_immediately(tmp_path, monkeypatch):
    provider = nex.NexGddpProvider()
    job = nex.NexSubsetJob(asset(), date(2015, 1, 3), date(2015, 1, 4))
    token = CancellationToken()
    calls = []

    def fail(*_args):
        calls.append(True)
        raise nex._NcssError("NCSS HTTP 500", retryable=True)

    def progress(_event):
        token.cancel()

    monkeypatch.setattr(provider, "_download", fail)
    with pytest.raises(CancelledError):
        provider._ncss_subset(job, request(tmp_path), tmp_path / "subset.nc", None, progress, token)
    assert len(calls) == 1


@pytest.mark.parametrize("backend", ["ncss", "aws"])
def test_storage_failure_does_not_split_or_fetch_global_by_default(tmp_path, monkeypatch, backend):
    provider = nex.NexGddpProvider()
    job = nex.NexSubsetJob(asset(backend=backend), date(2015, 1, 1), date(2015, 12, 31))
    monkeypatch.setattr(provider, "_resolution", lambda _request: ((job,), ()))
    monkeypatch.setattr(provider, "_aws_source", lambda *_args: pytest.fail("No global downloads without opt-in"))
    calls = []

    def fail(url, *_args):
        calls.append(parse_qs(urlparse(url).query))
        raise nex._NcssError("NASA dataset tracking/storage is inactive", retryable=True)

    monkeypatch.setattr(provider, "_download", fail)
    with pytest.raises(DownloadError, match="no global file was downloaded"):
        list(provider.slices(request(tmp_path, "2015", "2015"), tmp_path, null_progress, CancellationToken()))
    assert len(calls) == 4 and all(query["time"] == ["all"] for query in calls)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("timeout", [False, True])
def test_size_and_timeout_splitting_preserves_one_netcdf_and_exact_dates(tmp_path, monkeypatch, timeout):
    from geodaten.downloader.service import DownloadService

    provider = nex.NexGddpProvider()
    item = replace(request(tmp_path, "2016-01-30", "2016-02-02"), output_format=OutputFormat.NETCDF)
    job = nex.NexSubsetJob(asset(2016), date(2016, 1, 30), date(2016, 2, 2))
    monkeypatch.setattr(provider, "_resolution", lambda _request: ((job,), ()))
    monkeypatch.setattr("geodaten.downloader.service.get_provider", lambda _name: provider)
    monkeypatch.setattr(provider, "_aws_source", lambda *_args: pytest.fail("Splitting must stay spatial-subset-only"))
    calls = []

    def download(url, destination, *_args):
        query = parse_qs(urlparse(url).query)
        start, end = (date.fromisoformat(query[name][0][:10]) for name in ("time_start", "time_end"))
        calls.append((start, end))
        if start != end:
            raise nex._NcssError("timeout" if timeout else "request too large", can_split=True, retryable=timeout)
        return subset_file(destination, replace(job, start=start, end=end))

    monkeypatch.setattr(provider, "_download", download)
    result = DownloadService().download(item)
    assert len(result.outputs) == 1
    with Dataset(result.outputs[0]) as data:
        assert len(data.dimensions["time"]) == 4
        assert data.Conventions == "CF-1.13"
        np.testing.assert_array_equal(data.variables["pr"][:].reshape(4, 8, 8)[:, 0, 0], [30, 31, 32, 33])
    assert calls.count((job.start, job.end)) == (4 if timeout else 1)
    assert not list((tmp_path / "cache").rglob("sources"))


def test_valid_global_cache_can_be_reused_after_ncss_failure_without_opt_in(tmp_path, monkeypatch):
    provider = nex.NexGddpProvider()
    session = S3Session(source_file(tmp_path / "fixture.nc").read_bytes())
    original = provider._aws_source
    cached = original(asset(), request(tmp_path, allow_full_download=True), session, null_progress, CancellationToken())
    monkeypatch.setattr(provider, "_aws_source", lambda selected, item, _session, progress, cancel: original(selected, item, session, progress, cancel))
    job = nex.NexSubsetJob(asset(), date(2015, 1, 3), date(2015, 1, 4))
    monkeypatch.setattr(provider, "_resolution", lambda _request: ((job,), ()))

    def fail(*_args):
        raise nex._NcssError("NCSS HTTP 500", retryable=True)

    monkeypatch.setattr(provider, "_download", fail)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert len(list(provider.slices(request(tmp_path), workspace, null_progress, CancellationToken()))) == 2
    assert cached.exists() and session.gets == 1


def test_split_jobs_reuse_one_validated_fallback_source(tmp_path, monkeypatch):
    provider = nex.NexGddpProvider()
    job = nex.NexSubsetJob(asset(), date(2015, 1, 31), date(2015, 2, 2))
    source = source_file(tmp_path / "source.nc", days=33)
    monkeypatch.setattr(provider, "_resolution", lambda _request: ((job,), ()))
    subsets, fallbacks = [], []

    def subset(selected, *_args):
        subsets.append(selected)
        if len(subsets) == 1:
            raise nex._NcssError("request too large", can_split=True)
        raise DownloadError("NCSS unavailable")

    def fallback(*_args):
        fallbacks.append(True)
        return source

    monkeypatch.setattr(provider, "_ncss_subset", subset)
    monkeypatch.setattr(provider, "_aws_source", fallback)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    item = request(tmp_path, "2015-01-31", "2015-02-02", allow_full_download=True)
    slices = list(provider.slices(item, workspace, null_progress, CancellationToken()))
    assert [item.band for item in slices] == [31, 32, 33]
    assert len(subsets) == 2 and len(fallbacks) == 1
    assert source.exists() and not list(workspace.iterdir())
