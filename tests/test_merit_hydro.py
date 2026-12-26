import io
import tarfile
from dataclasses import replace
from hashlib import sha256
from json import loads

import netCDF4
import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_origin

from geodaten.common.errors import AuthenticationError, ConfigurationError, DownloadError
from geodaten.common.models import BBox, DownloadRequest, OutputFormat
from geodaten.downloader import merit_hydro as merit
from geodaten.downloader.service import DownloadService


def _request(tmp_path, variables=("dem", "elv"), fmt=OutputFormat.NETCDF, **kwargs):
    kwargs.setdefault("credentials", {"dropbox_access_token": "fixture-token", "dem_password": "fixture-dem", "hydro_password": "fixture-hydro"})
    return DownloadRequest("merit_hydro", BBox(85, 26, 87, 28), variables, fmt, tmp_path, **kwargs)


def _tile_bytes(tmp_path, name, value):
    path = tmp_path / name
    with rasterio.open(
        path, "w", driver="GTiff", width=5, height=5, count=1, dtype="float32",
        crs="EPSG:4326", transform=from_origin(85, 30, 1, 1), nodata=-9999,
    ) as raster:
        raster.write(np.full((5, 5), value, dtype="float32"), 1)
    return path.read_bytes()


def _archive_bytes(tmp_path):
    result = io.BytesIO()
    tile = _tile_bytes(tmp_path, "n25e085_elv.tif", 21)
    with tarfile.open(fileobj=result, mode="w:gz") as archive:
        for name, payload in (
            ("nested/n25e085_elv.tif", tile),
            ("nested/n25e090_elv.tif", b"non-overlapping data"),
            ("../../outside.txt", b"must not be extracted"),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return result.getvalue()


class Response:
    def __init__(self, *, status=200, data=None, body=b"", headers=None, interrupt=False):
        self.status_code, self.data, self.body = status, data, body
        self.headers, self.interrupt = headers or {}, interrupt

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def iter_content(self, chunk_size):
        yield self.body
        if self.interrupt:
            raise requests.ConnectionError("interrupted")


class Dropbox:
    def __init__(self, products, *, fail=False):
        self.products, self.fail = products, fail
        self.gets = []
        self.listings = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def post(self, url, *, headers, json=None, **_kwargs):
        if json is not None:
            key = next((name for name, link in merit._LINKS.items() if link == json.get("shared_link", {}).get("url")), None)
            if url.endswith("/continue"):
                return Response(data={"entries": [], "has_more": False})
            product = self.products[key]
            self.listings.append((key, json["path"]))
            assert json["shared_link"]["password"] == f"fixture-{key}"
            if not json["path"]:
                return Response(data={"entries": [{".tag": "folder", "name": "tiles"}], "has_more": False})
            entries = [
                {".tag": "file", "name": name, "size": len(body), "rev": "rev1",
                 "content_hash": sha256(sha256(body).digest()).hexdigest()}
                for name, body in product.items()
            ]
            return Response(data={"entries": entries, "has_more": True, "cursor": key + "-page2"})
        args = loads(headers["Dropbox-API-Arg"])
        key = next(name for name, link in merit._LINKS.items() if link == args["url"])
        assert args["link_password"] == f"fixture-{key}"
        payload = self.products[key][args["path"].split("/")[-1]]
        byte_range = headers.get("Range")
        self.gets.append((args["path"], byte_range))
        meta = {"Dropbox-API-Result": '{"rev":"rev1"}'}
        if byte_range:
            offset = int(byte_range.removeprefix("bytes=").removesuffix("-"))
            meta["Content-Range"] = f"bytes {offset}-{len(payload)-1}/{len(payload)}"
            return Response(status=206, body=payload[offset:], headers=meta)
        if self.fail:
            self.fail = False
            return Response(body=payload[:20], headers=meta, interrupt=True)
        return Response(body=payload, headers=meta)


@pytest.mark.parametrize("fmt", [OutputFormat.TIF, OutputFormat.NETCDF])
def test_merit_uses_both_shares_and_crops_selected_tiles(tmp_path, monkeypatch, fmt):
    dem = _tile_bytes(tmp_path, "n25e085_dem.tif", 17)
    dropbox = Dropbox({"dem": {"n25e085_dem.tif": dem, "n25e090_dem.tif": b"not needed"},
                       "hydro": {"elv_n00e060.tar.gz": _archive_bytes(tmp_path)}})
    monkeypatch.setattr(merit, "_session", lambda: dropbox)
    item = _request(tmp_path, fmt=fmt)
    service = DownloadService()
    plan = service.plan(item)
    assert plan.slice_count == 2 and plan.details["source_files"] == 2
    assert not dropbox.gets
    result = service.download(item)
    assert len(dropbox.gets) == 2
    assert not list(tmp_path.rglob("outside.txt"))
    assert "fixture-" not in result.manifest.read_text()
    if fmt is OutputFormat.NETCDF:
        assert len(result.outputs) == 1
        with netCDF4.Dataset(result.outputs[0]) as data:
            assert data.Conventions == "CF-1.13"
            assert "time" not in data.dimensions
            np.testing.assert_array_equal(data["dem"][:], np.full((2, 2), 17))
            np.testing.assert_array_equal(data["elv"][:], np.full((2, 2), 21))
    else:
        assert len(result.outputs) == 2
        for path, value in zip(result.outputs, [17, 21]):
            with rasterio.open(path) as data:
                assert data.count == 1 and tuple(data.bounds) == item.bbox.as_tuple()
                np.testing.assert_array_equal(data.read(1), np.full((2, 2), value))


def test_interrupted_merit_body_resumes_by_range(tmp_path, monkeypatch):
    dem = _tile_bytes(tmp_path, "n25e085_dem.tif", 17)
    dropbox = Dropbox({"dem": {"n25e085_dem.tif": dem}}, fail=True)
    monkeypatch.setattr(merit, "_session", lambda: dropbox)
    item = _request(tmp_path, ("dem",), credentials={"dropbox_access_token": "fixture-token", "dem_password": "fixture-dem"})
    service = DownloadService()
    with pytest.raises(DownloadError, match="ConnectionError"):
        service.download(item)
    assert len(service.download(item).outputs) == 1
    assert dropbox.gets == [("/tiles/n25e085_dem.tif", None), ("/tiles/n25e085_dem.tif", "bytes=20-")]
    assert all(product == "dem" for product, _ in dropbox.listings)


def test_credentials_and_validation_are_specific_to_requested_layers(tmp_path):
    provider = merit.MeritHydroProvider()
    with pytest.raises(AuthenticationError, match="HYDRO share password"):
        provider.plan(_request(tmp_path, ("elv",), credentials={"dropbox_access_token": "fixture-token"}))
    with pytest.raises(ConfigurationError, match="antimeridian"):
        provider.validate(replace(_request(tmp_path), bbox=BBox(178, 0, -178, 1)))


def test_plan_reports_missing_variables_when_partial_enabled(tmp_path, monkeypatch):
    dropbox = Dropbox({"hydro": {"n25e085_elv.tif": b"metadata only"}})
    monkeypatch.setattr(merit, "_session", lambda: dropbox)
    provider = merit.MeritHydroProvider()
    with pytest.raises(DownloadError, match="upa"):
        provider.plan(_request(tmp_path, ("elv", "upa")))
    plan = provider.plan(_request(tmp_path, ("elv", "upa"), allow_partial=True))
    assert plan.slice_count == 1 and "Omitting upa" in plan.warnings[0]
    assert not dropbox.gets
