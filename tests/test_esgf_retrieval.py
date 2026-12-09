from __future__ import annotations

import hashlib
from contextlib import nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np
import pytest
import requests
from urllib3.response import HTTPResponse

from geodaten.common.errors import CancelledError, ConfigurationError, DownloadError
from geodaten.common.models import BBox, DownloadRequest, OutputFormat, TimeRange
from geodaten.common.progress import CancellationToken
from geodaten.common.writers import NetCDFWriter, TiffWriter
import geodaten.downloader.cmip6_esgf as esgf


def request(tmp_path, *, experiments=("historical",), start="2000-01-01", end="2000-01-01"):
    return DownloadRequest(
        dataset="cmip6_esgf", bbox=BBox(-0.6, -0.6, 0.6, 0.6), variables=("tas",),
        time=TimeRange(start, end), output_format=OutputFormat.NETCDF,
        output_dir=tmp_path / "output", cache_dir=tmp_path / "cache",
        options={"experiment": experiments},
    )


def dataset(day="2000-01-01"):
    xr = pytest.importorskip("xarray")
    return xr.Dataset(
        {"tas": (("time", "lat", "lon"), np.ones((1, 3, 3), "float32"))},
        coords={"time": np.array([day], dtype="datetime64[D]"), "lat": [-1., 0., 1.], "lon": [-1., 0., 1.]},
    )


class Response:
    def __init__(self, status=200, body=b"Dataset { Float32 tas[time=1]; }", encoding=None):
        self.status_code = status
        self.raw = HTTPResponse(body=BytesIO(body), headers={"Content-Encoding": encoding} if encoding else {}, preload_content=False)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


class Session:
    def __init__(self, statuses=None):
        self.statuses = statuses or {}
        self.calls = []

    def get(self, url, **_kwargs):
        self.calls.append(url)
        return Response(self.statuses.get(url, 200))


def info(**overrides):
    return {"path": "CMIP6/tas_2000.nc", "OPENDAP": ["https://bad.test/tas.nc", "https://good.test/tas.nc"], **overrides}


def test_missing_stream_retries_a_healthy_replica_and_prefers_it_next_time(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    session = Session({"https://bad.test/tas.nc.dds": 404})
    opened = []

    def open_stream(url):
        opened.append(url)
        return dataset()

    monkeypatch.setattr(provider, "_open_stream", open_stream)
    source = provider._open_asset(info(), "tas", request(tmp_path), lambda _e: None, CancellationToken(), session)
    source.close()
    assert opened == ["https://good.test/tas.nc"]
    assert session.calls == ["https://bad.test/tas.nc.dds", "https://good.test/tas.nc.dds"]
    session.calls.clear()
    source = provider._open_asset(info(), "tas", request(tmp_path), lambda _e: None, CancellationToken(), session)
    source.close()
    assert session.calls == ["https://good.test/tas.nc.dds"]


def test_stream_open_failure_also_tries_next_replica(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()

    def open_stream(url):
        if "bad.test" in url:
            raise OSError("remote backend failure")
        return dataset()

    monkeypatch.setattr(provider, "_open_stream", open_stream)
    source = provider._open_asset(info(), "tas", request(tmp_path), lambda _e: None, CancellationToken(), Session())
    assert "tas" in source
    source.close()


def test_download_fallback_is_checksummed_atomic_and_reused(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    source = tmp_path / "source.nc"
    dataset().to_netcdf(source)
    payload = source.read_bytes()
    item = info(OPENDAP=[], HTTPServer=["https://bad.test/file.nc", "https://good.test/file.nc"],
                checksum=hashlib.sha256(payload).hexdigest(), checksum_type="SHA256", size=len(payload))
    downloads = []

    def download(url, destination, **_kwargs):
        downloads.append(url)
        destination.write_bytes(b"not NetCDF" if "bad.test" in url else payload)

    monkeypatch.setattr(esgf, "stream_download", download)
    events = []
    result = provider._open_asset(item, "tas", request(tmp_path), events.append, CancellationToken(), Session())
    result.close()
    assert len(downloads) == 2
    assert any(e.stage == "warning" and "complete source file" in e.message for e in events)
    assert not list((tmp_path / "cache").rglob("*.part"))
    result = provider._open_asset(item, "tas", request(tmp_path), events.append, CancellationToken(), Session())
    result.close()
    assert len(downloads) == 2


def test_all_replicas_failed_is_actionable_and_not_silently_omitted(tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    session = Session({"https://bad.test/tas.nc.dds": 404})
    with pytest.raises(DownloadError, match=r"tas_2000.nc.*HTTP 404"):
        provider._open_asset(info(OPENDAP=["https://bad.test/tas.nc"]), "tas", request(tmp_path),
                             lambda _e: None, CancellationToken(), session)


def test_cancellation_never_becomes_a_replica_failure(tmp_path):
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CancelledError):
        esgf.Cmip6EsgfProvider()._open_asset(info(), "tas", request(tmp_path), lambda _e: None, token, Session())


def test_replica_errors_do_not_expose_url_credentials(tmp_path):
    url = "https://account:secret@bad.test/tas.nc?token=hidden"
    session = Session({"https://account:secret@bad.test/tas.nc.dds?token=hidden": 404})
    events = []
    with pytest.raises(DownloadError) as error:
        esgf.Cmip6EsgfProvider()._open_asset(
            info(OPENDAP=[url]), "tas", request(tmp_path), events.append, CancellationToken(), session,
        )
    messages = str(error.value) + " ".join(event.message for event in events)
    assert "bad.test" in messages
    assert all(value not in messages for value in ("account", "secret", "hidden"))


def catalogue(records):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(records)
    return SimpleNamespace(df=frame, search=lambda **_kwargs: catalogue(records),
                           _get_file_info=lambda **_kwargs: [
                               info(key=r["key"], path=f"CMIP6/{r['experiment_id']}_19000101-23001231.nc") for r in records
                           ])


def records(experiments):
    return [{
        "key": experiment, "id": [f"CMIP6.{experiment}.v1"], "experiment_id": experiment,
        "variable_id": "tas", "grid_label": "gn", "source_id": "Model", "member_id": "r1i1p1f1", "table_id": "day",
    } for experiment in experiments]


def test_historical_and_two_ssps_write_distinct_outputs(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    experiments = ("historical", "ssp245", "ssp585")
    cat = catalogue(records(experiments))
    monkeypatch.setattr(provider, "_module", lambda: SimpleNamespace(ESGFCatalog=lambda: cat))
    monkeypatch.setattr(provider, "_settings", lambda *_args: nullcontext())
    monkeypatch.setattr(provider, "_open_asset", lambda item, *_args: dataset(
        "2014-12-31" if "historical" in item["key"] else "2015-01-01"
    ))
    item = request(tmp_path, experiments=experiments, start="2014-12-31", end="2015-01-01")
    provider.plan(item)
    nc = NetCDFWriter(item)
    tif = TiffWriter(replace(item, output_format=OutputFormat.TIF))
    for block in provider.slices(item, tmp_path, lambda _e: None, CancellationToken()):
        nc.write(block)
        tif.write(block)
    assert len(tif.close()) == 3
    (output,) = nc.close()
    netcdf = pytest.importorskip("netCDF4")
    with netcdf.Dataset(output) as result:
        assert list(result.variables["experiment"][:]) == list(experiments)


def test_missing_experiment_variable_pair_is_rejected(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    cat = catalogue(records(("historical",)))
    monkeypatch.setattr(provider, "_module", lambda: SimpleNamespace(ESGFCatalog=lambda: cat))
    monkeypatch.setattr(provider, "_settings", lambda *_args: nullcontext())
    with pytest.raises(ConfigurationError, match="ssp245/tas"):
        provider.plan(request(tmp_path, experiments=("historical", "ssp245"), start="2014", end="2015"))


def test_scenario_and_member_changes_use_local_definitions_without_network(monkeypatch):
    provider = esgf.Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_module", lambda: pytest.fail("Variable display must not query ESGF"))
    variables = provider.available_variables({})
    assert "tas" in {variable.id for variable in variables}
    for experiment in ("ssp245", "ssp585", ("historical", "ssp245")):
        assert provider.available_variables({"experiment": experiment}) is variables
    assert provider.available_variables({"member": "r2i1p1f1"}) is variables


def test_sources_are_opened_and_closed_one_at_a_time(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    cat = catalogue(records(("historical",)))
    cat._get_file_info = lambda **_kwargs: [
        info(key="historical", path=f"CMIP6/{year}.nc", file_start=f"{year}-01-01", file_end=f"{year}-12-31") for year in (2000, 2001)
    ]
    opened, closed = [], []

    def open_asset(item, *_args):
        opened.append(item["path"])
        source = dataset()
        source.set_close(lambda: closed.append(item["path"]))
        return source

    monkeypatch.setattr(provider, "_module", lambda: None)
    monkeypatch.setattr(provider, "_settings", lambda *_args: nullcontext())
    monkeypatch.setattr(provider, "_open_asset", open_asset)
    discovery = esgf.EsgfDiscovery(cat, "gn", 1, "id")
    iterator = provider._datasets(request(tmp_path, start="2000", end="2001"), discovery, lambda _e: None, CancellationToken())
    next(iterator)
    assert opened == ["CMIP6/2000.nc"]
    assert not closed
    next(iterator)
    assert opened == ["CMIP6/2000.nc", "CMIP6/2001.nc"]
    assert closed == ["CMIP6/2000.nc"]
    iterator.close()
    assert closed == opened


def test_failed_sources_require_allow_partial_and_report_omissions(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    cat = catalogue(records(("historical",)))
    monkeypatch.setattr(provider, "_module", lambda: None)
    monkeypatch.setattr(provider, "_settings", lambda *_args: nullcontext())

    def unavailable(*_args):
        raise DownloadError("all replicas unavailable")

    monkeypatch.setattr(provider, "_open_asset", unavailable)
    discovery = esgf.EsgfDiscovery(cat, "gn", 1, "id")
    events = []
    with pytest.raises(DownloadError, match="replicas unavailable"):
        list(provider._datasets(request(tmp_path), discovery, events.append, CancellationToken()))
    item = replace(request(tmp_path), allow_partial=True)
    assert list(provider._datasets(item, discovery, events.append, CancellationToken())) == []
    assert any(e.stage == "warning" and "Omitting historical/tas" in e.message for e in events)


def test_native_remote_reads_do_not_create_global_dask_chunks(monkeypatch):
    calls = []
    monkeypatch.setattr(esgf, "require_module", lambda *_args: SimpleNamespace(
        open_dataset=lambda url, **kwargs: calls.append((url, kwargs))
    ))
    esgf.Cmip6EsgfProvider._open_stream("https://example.test/data.nc")
    assert calls == [("https://example.test/data.nc", {
        "engine": "netcdf4", "chunks": None, "cache": False,
    })]


def test_ssp_does_not_silently_discard_requested_historical_dates(tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    item = request(tmp_path, experiments=("ssp245",), start="2010", end="2020")
    with pytest.raises(ConfigurationError, match="complete requested dates"):
        provider._discover(item)


class CatalogueResponse(Response):
    def __init__(self, docs, total=None):
        super().__init__()
        self.payload = {"response": {"docs": docs, "numFound": len(docs) if total is None else total}}

    def json(self):
        return self.payload


class CatalogueSession(Session):
    def __init__(self, pages, statuses=None):
        super().__init__(statuses)
        self.pages = pages
        self.queries = []

    def get(self, url, **kwargs):
        if not url.endswith("/esg-search/search"):
            return super().get(url, **kwargs)
        self.queries.append((url, kwargs))
        return self.pages[(urlsplit(url).hostname, kwargs["params"]["offset"])]


def replica_doc(item, host="healthy.test", **overrides):
    return {
        "id": ".".join(Path(item["path"]).parts) + "|" + host,
        "checksum": [item["checksum"]], "checksum_type": [item.get("checksum_type") or "SHA256"],
        "size": item["size"], "url": [f"https://{host}/file.nc|application/netcdf|HTTPServer"],
        **overrides,
    }


def test_failed_primary_uses_verified_cross_catalogue_file_and_reuses_cache(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    source = tmp_path / "source.nc"
    dataset().to_netcdf(source)
    payload = source.read_bytes()
    item = info(OPENDAP=["https://bad.test/tas.nc"], HTTPServer=["https://bad.test/file.nc"],
                checksum=hashlib.sha256(payload).hexdigest(), checksum_type="SHA256", size=len(payload))
    session = CatalogueSession({("index.test", 0): CatalogueResponse([
        replica_doc(item, "corrupt.test"), replica_doc(item), replica_doc(item),
    ])}, statuses={"https://bad.test/tas.nc.dds": 404})
    monkeypatch.setattr(provider, "_module", lambda: SimpleNamespace(conf={"solr_indices": {"index.test": False}}))
    downloads = []

    def download(url, destination, **_kwargs):
        downloads.append(url)
        if "bad.test" in url:
            try:
                Response(404).raise_for_status()
            except requests.HTTPError as error:
                raise DownloadError("wrapped failure") from error
        destination.write_bytes(b"not NetCDF" if "corrupt.test" in url else payload)

    monkeypatch.setattr(esgf, "stream_download", download)
    events = []
    result = provider._open_asset(item, "tas", request(tmp_path), events.append, CancellationToken(), session)
    assert result.tas.shape == (1, 3, 3)
    result.close()
    assert downloads == ["https://bad.test/file.nc", "https://corrupt.test/file.nc", "https://healthy.test/file.nc"]
    assert len(session.queries) == 1
    assert session.queries[0][1]["timeout"] == (5, 10)
    assert session.queries[0][1]["params"]["title"] == "tas_2000.nc"
    assert any("bad.test HTTPServer unavailable (HTTP 404)" in event.message for event in events)
    assert not list((tmp_path / "cache").rglob("*.part"))
    result = provider._open_asset(item, "tas", request(tmp_path), events.append, CancellationToken(), session)
    result.close()
    assert len(downloads) == 3
    assert len(session.queries) == 1


def test_healthy_primary_never_queries_other_catalogues(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_open_stream", lambda _url: dataset())
    monkeypatch.setattr(provider, "_alternate_replicas", lambda *_args: pytest.fail("unnecessary fallback"))
    result = provider._open_asset(info(), "tas", request(tmp_path), lambda _e: None, CancellationToken(), Session())
    result.close()


@pytest.mark.parametrize("overrides", [
    {"id": "CMIP6.v2.tas_2000.nc|different.test"},
    {"checksum": ["cd" * 32]}, {"checksum_type": ["MD5"]}, {"size": 999},
    {"checksum": []}, {"url": None}, {"id": None},
])
def test_cross_catalogue_rejects_mismatched_or_malformed_records(monkeypatch, overrides):
    provider = esgf.Cmip6EsgfProvider()
    item = info(checksum="ab" * 32, checksum_type="SHA-256", size=1234)
    session = CatalogueSession({("index.test", 0): CatalogueResponse([
        replica_doc(item, "wrong.test", **overrides), replica_doc(item),
    ])})
    monkeypatch.setattr(provider, "_module", lambda: SimpleNamespace(conf={"solr_indices": {"index.test": False}}))
    (result,) = provider._alternate_replicas(item, lambda _e: None, CancellationToken(), session)
    assert result["HTTPServer"] == ["https://healthy.test/file.nc"]
    assert result["path"] == item["path"]
    assert result["checksum"] == item["checksum"]


def test_cross_catalogue_paginates_deduplicates_and_normalizes_opendap(monkeypatch):
    provider = esgf.Cmip6EsgfProvider()
    item = info(checksum="ab" * 32, size=1234)
    original = replica_doc(item, url=["https://bad.test/tas.nc.html|application/opendap-html|OPENDAP"])
    alternate = replica_doc(item, url=[
        "not a record", "https://[bad/file.nc|application/netcdf|HTTPServer",
        "ftp://healthy.test/file.nc|application/netcdf|HTTPServer",
        "https://healthy.test/file.nc.html?token=hidden|application/opendap-html|OPENDAP",
    ])
    session = CatalogueSession({
        ("a.test", 0): CatalogueResponse([original], total=2),
        ("a.test", 1): CatalogueResponse([alternate], total=2),
        ("b.test", 0): CatalogueResponse([alternate]),
    })
    monkeypatch.setattr(provider, "_module", lambda: SimpleNamespace(conf={"solr_indices": {"b.test": False, "a.test": False}}))
    (result,) = provider._alternate_replicas(item, lambda _e: None, CancellationToken(), session)
    assert result["OPENDAP"] == ["https://healthy.test/file.nc?token=hidden"]
    assert [query[1]["params"]["offset"] for query in session.queries] == [0, 1, 0]


def test_unavailable_catalogue_does_not_prevent_later_replicas(monkeypatch):
    provider = esgf.Cmip6EsgfProvider()
    item = info(checksum="ab" * 32, size=1234)
    session = CatalogueSession({
        ("a.test", 0): Response(503),
        ("b.test", 0): CatalogueResponse([replica_doc(item)]),
    })
    monkeypatch.setattr(provider, "_module", lambda: SimpleNamespace(conf={"solr_indices": {"a.test": False, "b.test": False}}))
    events = []
    assert len(list(provider._alternate_replicas(item, events.append, CancellationToken(), session))) == 1
    assert any("a.test unavailable (HTTP 503)" in event.message for event in events)


def test_cross_catalogue_cancellation_stops_before_downloading(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()
    item = info(OPENDAP=[], checksum="ab" * 32, size=1234)
    token = CancellationToken()
    response = CatalogueResponse([replica_doc(item)])
    original_json = response.json

    def cancel_after_query():
        token.cancel()
        return original_json()

    response.json = cancel_after_query
    session = CatalogueSession({("index.test", 0): response})
    monkeypatch.setattr(provider, "_module", lambda: SimpleNamespace(conf={"solr_indices": {"index.test": False}}))
    monkeypatch.setattr(esgf, "stream_download", lambda *_args, **_kwargs: pytest.fail("download after cancellation"))
    with pytest.raises(CancelledError):
        provider._open_asset(item, "tas", request(tmp_path), lambda _e: None, token, session)


def test_wrapped_http_errors_and_cached_failures_remain_clear_and_redacted(monkeypatch, tmp_path):
    provider = esgf.Cmip6EsgfProvider()

    def download(*_args, **_kwargs):
        try:
            Response(404).raise_for_status()
        except requests.HTTPError as error:
            raise DownloadError("https://account:secret@bad.test/file.nc?token=hidden") from error

    monkeypatch.setattr(esgf, "stream_download", download)
    item = info(OPENDAP=["https://bad.test/tas.nc"], HTTPServer=["https://account:secret@bad.test/file.nc?token=hidden"])
    session = Session({"https://bad.test/tas.nc.dds": 404})
    for _ in range(2):
        with pytest.raises(DownloadError) as error:
            provider._open_asset(item, "tas", request(tmp_path), lambda _e: None, CancellationToken(), session)
        assert "bad.test OPENDAP: HTTP 404" in str(error.value)
        assert "bad.test HTTPServer: HTTP 404" in str(error.value)
        assert all(value not in str(error.value) for value in ("account", "secret", "hidden"))
