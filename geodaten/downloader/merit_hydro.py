"""Static MERIT Hydro and DEM subsets from the official Dropbox shares."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re
import tarfile
from pathlib import Path, PurePosixPath
from typing import Iterator

import rasterio
import requests

from geodaten.common.auth import require_credentials
from geodaten.common.errors import AuthenticationError, ConfigurationError, DownloadError
from geodaten.common.gdal import mosaic_to_cog, require_commands, validate_raster
from geodaten.common.io import atomic_path, cache_root, copy_stream, make_session, stream_download
from geodaten.common.models import CredentialField, DatasetSpec, DownloadPlan, DownloadRequest, RasterSlice, VariableSpec
from geodaten.common.progress import CancellationToken, ProgressCallback, ProgressEvent
from geodaten.downloader.base import Provider


_LINKS = {
    "dem": "https://www.dropbox.com/scl/fo/bjsd03zm1ari3x7zuf2ac/AH95qKkpN-VpoqAObk5RQGI?rlkey=pnobdlzoclhdkpsbpctnmer2n&dl=0",
    "hydro": "https://www.dropbox.com/scl/fo/fw8qrf73zhzmo6p92gbxv/AIlVRfnQVEWOyXEimsK2qKk?rlkey=a0be5opyb2kpkf0ssbvau8y9q&dl=0",
}
_API = "https://api.dropboxapi.com/2/files/"
_CONTENT = "https://content.dropboxapi.com/2/sharing/get_shared_link_file"
_VAR = r"dem|elv|dir|upa|upg|wth|hnd"
_COORD = r"([ns]\d{2})([ew]\d{3})"
_ARCHIVE = re.compile(rf"^({_VAR})(?:_tif)?_{_COORD}\.tar(?:\.gz)?$", re.I)
_TILE = re.compile(rf"^{_COORD}_({_VAR})\.tiff?$", re.I)
_HALF_CELL = 1 / 2400


def _file_info(name: str) -> tuple[str, int, int, int] | None:
    if match := _ARCHIVE.fullmatch(name):
        variable, lat, lon = match.groups()
        step = 30
    elif match := _TILE.fullmatch(name):
        lat, lon, variable = match.groups()
        step = 5
    else:
        return None
    south = int(lat[1:]) * (-1 if lat[0].lower() == "s" else 1)
    west = int(lon[1:]) * (-1 if lon[0].lower() == "w" else 1)
    return variable.lower(), west, south, step


def _intersects(info, bbox) -> bool:
    _, x, y, step = info
    # Filenames refer to pixel centers, not pixel edges.
    return (
        y - _HALF_CELL < bbox.north and y + step - _HALF_CELL > bbox.south
        and x - _HALF_CELL < bbox.east and x + step - _HALF_CELL > bbox.west
    )


def _session():
    session = make_session(retries=2)
    session.get_adapter(_API).max_retries.allowed_methods |= {"POST"}
    return session


def _list_files(session, product, token, password):
    pending = [""]
    while pending:
        folder = pending.pop()
        endpoint = "list_folder"
        payload = {"path": folder, "shared_link": {"url": _LINKS[product], "password": password}}
        cursors = set()
        while True:
            try:
                with session.post(_API + endpoint, headers={"Authorization": f"Bearer {token}"},
                                  json=payload, timeout=(10, 60), allow_redirects=False) as response:
                    if response.status_code in {401, 403, 409}:
                        raise AuthenticationError(f"Cannot access MERIT {product} on Dropbox; check the token, scopes and share password.")
                    if response.status_code != 200:
                        raise DownloadError(f"MERIT Dropbox listing returned HTTP {response.status_code}")
                    page = response.json()
            except (requests.RequestException, ValueError):
                raise DownloadError(f"Could not list MERIT {product} files from Dropbox") from None
            if not isinstance(page, dict) or not isinstance(page.get("entries"), list):
                raise DownloadError("Invalid MERIT Dropbox listing")
            for entry in page["entries"]:
                if not isinstance(entry, dict):
                    raise DownloadError("Invalid MERIT Dropbox entry")
                name = entry.get("name")
                if not isinstance(name, str) or name in {"", ".", ".."} or any(char in name for char in "/\\\0"):
                    raise DownloadError("Unsafe MERIT Dropbox filename")
                child = f"{folder}/{name}"
                if entry.get(".tag") == "folder":
                    pending.append(child)
                elif entry.get(".tag") == "file":
                    yield child, entry
            if not page.get("has_more"):
                break
            cursor = page.get("cursor")
            if not isinstance(cursor, str) or not cursor or cursor in cursors:
                raise DownloadError("Invalid MERIT Dropbox pagination")
            cursors.add(cursor)
            endpoint, payload = "list_folder/continue", {"cursor": cursor}


@dataclass(frozen=True)
class _Asset:
    product: str
    variable: str
    path: str
    revision: str
    size: int
    archive: bool
    content_hash: str | None


def _dropbox_revision(response) -> str | None:
    try:
        return json.loads(response.headers.get("Dropbox-API-Result", "{}")).get("rev")
    except (ValueError, AttributeError):
        return None


def _valid_asset(path: Path, asset: _Asset, cancel: CancellationToken) -> bool:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != asset.size:
        return False
    if asset.content_hash is None:
        return True
    # Dropbox's checksum hashes the concatenated SHA-256 digests of 4 MiB blocks.
    digest = sha256()
    with path.open("rb") as source:
        while block := source.read(4 * 1024**2):
            cancel.check()
            digest.update(sha256(block).digest())
    return digest.hexdigest() == asset.content_hash


def _download_asset(session, asset, target, secrets, progress, cancel) -> None:
    if _valid_asset(target, asset, cancel):
        progress(ProgressEvent("download", f"Reusing MERIT source {target.name}"))
        return
    args = {"url": _LINKS[asset.product], "path": asset.path, "link_password": secrets[f"{asset.product}_password"]}
    with atomic_path(target) as temporary:
        stream_download(
            _CONTENT, temporary, resume_path=target, method="POST", session=session,
            headers={"Authorization": f"Bearer {secrets['dropbox_access_token']}", "Dropbox-API-Arg": json.dumps(args)},
            expected_size=asset.size, revision=asset.revision, response_revision=_dropbox_revision,
            progress=progress, cancel=cancel,
        )
        if not _valid_asset(temporary, asset, cancel):
            raise DownloadError(f"MERIT source failed size/checksum validation: {target.name}")


def _tiles(archive, tile_dir, bbox, variable, progress, cancel):
    try:
        with tarfile.open(archive, "r|*") as source:
            for member in source:
                cancel.check()
                name = PurePosixPath(member.name).name.lower()
                info = _file_info(name)
                if not member.isfile() or not info or info[0] != variable or info[3] != 5 or not _intersects(info, bbox):
                    continue
                target = tile_dir / name
                if not (target.is_file() and target.stat().st_size == member.size and validate_raster(target, bands=1)):
                    progress(ProgressEvent("transform", f"Extracting MERIT tile {name}"))
                    with atomic_path(target, suffix=".tif") as temporary:
                        with source.extractfile(member) as reader, temporary.open("wb") as writer:
                            size = copy_stream(reader, writer, cancel=cancel)
                        if size != member.size or not validate_raster(temporary, bands=1):
                            raise DownloadError(f"Invalid MERIT tile {name}")
                yield target
    except (tarfile.TarError, OSError):
        raise DownloadError(f"Could not extract MERIT archive {archive.name}") from None


class MeritHydroProvider(Provider):
    spec = DatasetSpec(
        id="merit_hydro", title="MERIT Hydro and DEM", summary="Static 3 arc-second terrain and hydrography.",
        group="Terrain", temporal=False,
        variables=(
            VariableSpec("dem", "MERIT DEM elevation", "m", "surface_altitude"),
            VariableSpec("elv", "Hydrologically adjusted elevation", "m", "surface_altitude"),
            VariableSpec("dir", "D8 flow direction", "1"),
            VariableSpec("upa", "Upstream drainage area", "km2"),
            VariableSpec("upg", "Upstream drainage pixel count", "1"),
            VariableSpec("wth", "River channel width", "m"),
            VariableSpec("hnd", "Height above nearest drainage", "m"),
        ),
        credentials=(
            CredentialField("dropbox_access_token", "Dropbox access token", ("DROPBOX_ACCESS_TOKEN",), persist=False),
            CredentialField("hydro_password", "MERIT Hydro password", ("MERIT_HYDRO_PASSWORD",), required=False, persist=False),
            CredentialField("dem_password", "MERIT DEM password", ("MERIT_DEM_PASSWORD",), required=False, persist=False),
        ),
        source_url="https://global-hydrodynamics.github.io/MERIT_Hydro/",
        citation="Yamazaki et al. (2019), MERIT Hydro; Yamazaki et al. (2017), MERIT DEM.",
        license="CC BY-NC 4.0 or ODbL 1.0; register for access.",
    )

    def __init__(self) -> None:
        self._planned = None

    def validate(self, request: DownloadRequest) -> None:
        super().validate(request)
        if request.bbox.south < -60:
            raise ConfigurationError("MERIT coverage is limited to 60°S–90°N")
        if request.bbox.crosses_antimeridian:
            raise ConfigurationError("Split MERIT requests at the antimeridian and download each side separately")

    def _credentials(self, request):
        secrets = require_credentials(self.spec.credentials, request.credentials)
        products = (("dem",) if "dem" in request.variables else ()) + (
            ("hydro",) if any(name != "dem" for name in request.variables) else ()
        )
        for product in products:
            if not secrets.get(f"{product}_password"):
                raise AuthenticationError(f"Provide the MERIT {product.upper()} share password issued after registration.")
        return products, secrets

    def _resolve(self, request, session, products, secrets):
        assets = []
        seen = set()
        for product in products:
            for path, entry in _list_files(session, product, secrets["dropbox_access_token"], secrets[f"{product}_password"]):
                name = PurePosixPath(path).name
                info = _file_info(name)
                if not info or info[0] not in request.variables or (info[0] == "dem") != (product == "dem") or not _intersects(info, request.bbox):
                    continue
                revision, size = entry.get("rev"), entry.get("size")
                if not isinstance(revision, str) or not revision or type(size) is not int or size <= 0:
                    raise DownloadError(f"MERIT Dropbox metadata lacks revision or size for {name}")
                if info in seen:
                    raise DownloadError(f"Duplicate MERIT source coordinates for {name}")
                seen.add(info)
                assets.append(_Asset(product, info[0], path, revision, size, info[3] == 30, entry.get("content_hash")))
        missing = sorted(set(request.variables) - {asset.variable for asset in assets})
        if not assets or (missing and not request.allow_partial):
            raise DownloadError(f"No overlapping MERIT files for {', '.join(missing)}")
        warnings = tuple(f"Omitting {variable}: no overlapping MERIT source files." for variable in missing)
        return tuple(sorted(assets, key=lambda a: (a.archive, a.path))), warnings

    def plan(self, request: DownloadRequest) -> DownloadPlan:
        self.validate(request)
        products, secrets = self._credentials(request)
        with _session() as session:
            assets, warnings = self._resolve(request, session, products, secrets)
        self._planned = request.fingerprint, assets, warnings
        identity = sha256(json.dumps([(asset.path, asset.revision, asset.size) for asset in assets]).encode()).hexdigest()
        return DownloadPlan(
            self.spec.id, period_count=1, slice_count=len({asset.variable for asset in assets}),
            estimated_bytes=sum(asset.size for asset in assets), source_identity="dropbox:" + identity,
            details={"source_files": len(assets), "resolution_arc_seconds": 3},
            warnings=warnings,
        )

    def slices(
        self, request: DownloadRequest, workspace: Path, progress: ProgressCallback, cancel: CancellationToken,
    ) -> Iterator[RasterSlice]:
        self.validate(request)
        require_commands("gdalinfo", "gdal_translate", "gdalbuildvrt", "gdalwarp")
        products, secrets = self._credentials(request)
        planned, self._planned = self._planned, None
        with _session() as session:
            assets, warnings = planned[1:] if planned and planned[0] == request.fingerprint else self._resolve(request, session, products, secrets)
            for warning in warnings:
                progress(ProgressEvent("warning", warning))
            shape = None
            for variable in request.variables:
                selected = [asset for asset in assets if asset.variable == variable]
                if not selected:
                    continue
                sources = {}
                for asset in selected:
                    cancel.check()
                    identity = sha256(f"{asset.path}\0{asset.revision}".encode()).hexdigest()[:20]
                    source_dir = cache_root(request) / self.spec.id / variable / identity
                    target = source_dir / PurePosixPath(asset.path).name
                    _download_asset(session, asset, target, secrets, progress, cancel)
                    for tile in (_tiles(target, source_dir / "tiles", request.bbox, variable, progress, cancel) if asset.archive else (target,)):
                        if not validate_raster(tile, bands=1):
                            raise DownloadError(f"Invalid MERIT raster: {tile.name}")
                        sources.setdefault(tile.name.lower(), tile)
                if not sources:
                    message = f"No MERIT {variable} tiles intersect the requested extent"
                    if request.allow_partial:
                        progress(ProgressEvent("warning", message))
                        continue
                    raise DownloadError(message)
                with rasterio.open(next(iter(sources.values()))) as raster:
                    nodata = raster.nodata
                    if nodata is None:
                        nodata = (247 if raster.dtypes[0] == "uint8" else -9) if variable == "dir" else -9999
                    if shape is None:
                        shape = (
                            max(1, math.ceil(round(request.bbox.width / raster.res[0], 9))),
                            max(1, math.ceil(round((request.bbox.north - request.bbox.south) / raster.res[1], 9))),
                        )
                layer = next(layer for layer in self.spec.variables if layer.id == variable)
                local = workspace / f"{variable}.tif"
                mosaic_to_cog(list(sources.values()), local, bbox=request.bbox, shape=shape, nodata=nodata, cancel=cancel)
                try:
                    yield RasterSlice(variable, local, attrs={"long_name": layer.title, "units": layer.units, "_FillValue": nodata})
                finally:
                    local.unlink(missing_ok=True)
