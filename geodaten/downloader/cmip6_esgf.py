"""CMIP6 subsets discovered and retrieved through intake-esgf."""

from __future__ import annotations

import calendar
import hashlib
import json
import re
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
from itertools import product
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import rasterio
import requests
from rasterio.transform import from_origin

from geodaten.common.errors import CancelledError, ConfigurationError, DownloadError, OutputError
from geodaten.common.io import atomic_path, cache_root, checksum, make_session, safe_component, stream_download
from geodaten.common.models import (
    DatasetSpec,
    DownloadPlan,
    DownloadRequest,
    OptionSpec,
    RasterBlock,
    RasterSlice,
    VariableSpec,
)
from geodaten.common.progress import CancellationToken, ProgressCallback, ProgressEvent, null_progress
from geodaten.common.resume import restore_raster, save_checkpoint
from geodaten.downloader.base import Provider, require_module
from geodaten.downloader.cmip6_metadata import model_ids, variable_specs


MAX_READ_BLOCK_BYTES = 512 * 1024 * 1024
NODATA = -9999.0
_ESGF_LOCK = RLock()
EXPERIMENTS = ("historical", "ssp126", "ssp245", "ssp370", "ssp585")


@dataclass(frozen=True)
class EsgfDiscovery:
    catalog: Any
    grid: str
    result_count: int
    source_identity: str
    experiments: tuple[str, ...] = ("historical",)
    warnings: tuple[str, ...] = ()
    files: tuple[Mapping[str, Any], ...] | None = None


def _experiments(value: Any) -> tuple[str, ...]:
    values = value.replace(",", " ").split() if isinstance(value, str) else tuple(value or ())
    return tuple(name for name in EXPERIMENTS if name in values)


def _failure_reason(error: BaseException) -> str:
    cause: BaseException | None = error
    while cause is not None:
        status = getattr(getattr(cause, "response", None), "status_code", None)
        if status is not None:
            return f"HTTP {status}"
        cause = cause.__cause__
    return type(error).__name__


def _date(value: str, *, end: bool) -> date:
    if re.fullmatch(r"\d{4}", value):
        return date(int(value), 12 if end else 1, 31 if end else 1)
    if re.fullmatch(r"\d{4}-\d{2}", value):
        year, month = map(int, value.split("-"))
        return date(year, month, calendar.monthrange(year, month)[1] if end else 1)
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ConfigurationError(
            "CMIP6 ESGF dates must be earliest/latest, YYYY, YYYY-MM, or YYYY-MM-DD"
        ) from exc


def _intersecting_indices(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise DownloadError("CMIP6 ESGF returned invalid spatial coordinates")
    order = np.argsort(values)
    sorted_values = values[order]
    unique = np.concatenate(([True], np.diff(sorted_values) > 1e-10))
    sorted_values = sorted_values[unique]
    order = order[unique]
    if sorted_values.size < 2:
        raise DownloadError("CMIP6 ESGF spatial coordinates are incomplete")
    middle = (sorted_values[:-1] + sorted_values[1:]) / 2
    edges = np.concatenate(
        (
            [sorted_values[0] - (middle[0] - sorted_values[0])],
            middle,
            [sorted_values[-1] + (sorted_values[-1] - middle[-1])],
        )
    )
    return order[(edges[1:] > lower) & (edges[:-1] < upper)]


def _target_axis(selected: np.ndarray, source: np.ndarray) -> tuple[np.ndarray, float]:
    spacing = float(np.median(np.diff(np.unique(np.sort(source)))))
    if selected.size == 1:
        return selected.copy(), spacing
    target = np.linspace(float(selected[0]), float(selected[-1]), selected.size)
    return target, float(target[1] - target[0])


def _catalog_identity(frame: Any, files: tuple[Mapping[str, Any], ...] = ()) -> str:
    identifiers: list[str] = []
    for value in frame["id"]:
        values = value if isinstance(value, (tuple, list, set)) else (value,)
        identifiers.extend(str(item) for item in values)
    assets = sorted((str(info["path"]), str(info.get("checksum_type")), str(info.get("checksum"))) for info in files)
    payload = json.dumps([sorted(set(identifiers)), assets], separators=(",", ":"))
    return "esgf:" + hashlib.sha256(payload.encode()).hexdigest()


def _file_dates(info: Mapping[str, Any]) -> tuple[str, str] | None:
    match = re.search(r"_(\d{4,14})-(\d{4,14})(?:\D|$)", Path(str(info["path"])).name)
    if match:
        bounds = []
        for value, end in zip(match.groups(), (False, True)):
            if len(value) not in {4, 6, 8, 10, 12, 14}:
                return None
            month = value[4:6] if len(value) >= 6 else ("12" if end else "01")
            day = value[6:8] if len(value) >= 8 else ("99" if end else "01")
            if not 1 <= int(month) <= 12 or (len(value) >= 8 and not 1 <= int(day) <= 31):
                return None
            bounds.append(f"{value[:4]}-{month}-{day}")
        return (bounds[0], bounds[1]) if bounds[0] <= bounds[1] else None
    if info.get("file_start") is not None and info.get("file_end") is not None:
        return str(info["file_start"])[:10], str(info["file_end"])[:10]
    return None


def _covers_dates(files: list[Mapping[str, Any]], start: str | None, end: str | None, *, static: bool) -> bool:
    if static:
        return bool(files)
    spans = sorted(span for info in files if (span := _file_dates(info)) is not None)
    if not spans or (start is not None and spans[0][0] > start):
        return False
    covered = spans[0][1]
    for lower, upper in spans[1:]:
        if lower > covered:
            y0, m0, d0 = map(int, covered.split("-"))
            y1, m1, d1 = map(int, lower.split("-"))
            # File records lack calendars; allow native noleap/360_day month ends.
            adjacent = (
                (y0, m0) == (y1, m1) and d1 == d0 + 1
                or y1 * 12 + m1 == y0 * 12 + m0 + 1 and d1 == 1 and d0 >= (28 if m0 == 2 else 30)
            )
            if not adjacent:
                return False
        covered = max(covered, upper)
    return end is None or covered >= end


def _coordinate_name(dataset: Any, *names: str) -> str:
    for name in names:
        if name in dataset.coords:
            return name
    raise DownloadError(f"CMIP6 ESGF dataset has no {'/'.join(names)} coordinate")


def _block_ranges(steps: int, cells: int) -> Iterator[tuple[int, int]]:
    per_step = max(1, cells * np.dtype("float32").itemsize)
    block_steps = max(1, min(4096, MAX_READ_BLOCK_BYTES // per_step))
    for start in range(0, steps, block_steps):
        yield start, min(steps, start + block_steps)


class Cmip6EsgfProvider(Provider):
    spec = DatasetSpec(
        id="cmip6_esgf",
        title="CMIP6 ESGF",
        summary="Native CMIP6 data with bundled variable definitions and live ESGF availability checks.",
        group="Climate",
        variables=tuple(sorted(variable_specs("day"), key=lambda variable: variable.id != "pr")),
        dynamic_variables=True,
        variable_note="Table-defined variable candidates; model/member/experiment availability is checked during Plan/Download.",
        options=(
            OptionSpec(
                "table",
                "CMIP6 table",
                default="day",
                required=True,
                description="Frequency/realm table, e.g. day, Amon, Omon, 3hr, fx or Ofx.",
            ),
            OptionSpec(
                "model",
                "Source model",
                default="MPI-ESM1-2-HR",
                required=True,
                choices=model_ids(),
                allow_custom=True,
                description="CMIP6 source_id; choose a model or enter an identifier not in the bundled list.",
            ),
            OptionSpec(
                "experiment",
                "Experiments",
                default=("historical",),
                choices=EXPERIMENTS,
                multiple=True,
                required=True,
            ),
            OptionSpec(
                "member",
                "Ensemble member",
                default="r1i1p1f1",
                required=True,
                description="Any variant_label advertised for the selected model.",
            ),
            OptionSpec(
                "grid",
                "Grid label",
                default=None,
                description="Leave empty when the search returns one grid.",
            ),
        ),
        source_url="https://esgf-node.llnl.gov/projects/cmip6/",
        citation="Eyring et al. (2016), Overview of the Coupled Model Intercomparison Project Phase 6.",
        license="CMIP6 terms of use; individual model licences apply",
    )

    def __init__(self) -> None:
        self._resolved: dict[str, tuple[float, EsgfDiscovery]] = {}
        self._preferred_hosts: list[str] = []
        self._failed_streams: OrderedDict[str, tuple[float, str]] = OrderedDict()

    def validate(self, request: DownloadRequest) -> None:
        super().validate(request)
        if not _experiments(self.option(request, "experiment")):
            raise ConfigurationError("Select at least one CMIP6 experiment")
        for value in request.variables:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
                raise ConfigurationError(f"Invalid CMIP6 variable identifier: {value!r}")
        table = str(self.option(request, "table"))
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_]*", table):
            raise ConfigurationError(f"Invalid CMIP6 table identifier: {table!r}")
        if request.bbox.crosses_antimeridian:
            raise ConfigurationError("CMIP6 ESGF does not support antimeridian-crossing extents")
        assert request.time is not None
        start = None if request.time.start.lower() == "earliest" else _date(
            request.time.start, end=False
        )
        end = None if request.time.end.lower() == "latest" else _date(
            request.time.end, end=True
        )
        if start is not None and end is not None and start > end:
            raise ConfigurationError("CMIP6 ESGF start date must not be after end date")

    @staticmethod
    def _module() -> Any:
        return require_module("intake_esgf", "cmip6")

    @contextmanager
    def _settings(self, module: Any, request: DownloadRequest | None = None) -> Iterator[None]:
        settings: dict[str, Any] = {}
        if request is not None:
            source_cache = cache_root(request) / self.spec.id
            source_cache.mkdir(parents=True, exist_ok=True)
            settings.update(local_cache=[str(source_cache)], num_threads=request.workers)
        # intake-esgf configuration is global, including during GUI discovery.
        with _ESGF_LOCK, module.conf.set(
            **settings,
            break_on_error=True,
            confirm_download=False,
            prefer_streaming=True,
            indices={
                "ESGF2-US-1.5-Catalog": True,
                "discovery.east.esgf.io": False,
                "discovery.west.esgf.io": False,
            },
        ):
            yield

    def _search_facets(self, options: Mapping[str, Any]) -> dict[str, Any]:
        values = {option.id: options.get(option.id, option.default) for option in self.spec.options}
        facets = {
            "project": "CMIP6",
            "source_id": str(values["model"]),
            "experiment_id": list(_experiments(values["experiment"])),
            "variant_label": str(values["member"]),
            "table_id": str(values["table"]),
            "latest": True,
            "retracted": False,
        }
        if values["grid"]:
            facets["grid_label"] = str(values["grid"])
        return facets

    def cached_variables(self, options: Mapping[str, Any]) -> tuple[VariableSpec, ...]:
        return self.available_variables(options)

    def available_variables(self, options: Mapping[str, Any]) -> tuple[VariableSpec, ...]:
        """Return local candidates; _discover validates actual publication availability."""

        return variable_specs(str(options.get("table", "day")))

    def _discover(self, request: DownloadRequest) -> EsgfDiscovery:
        module = self._module()
        assert request.time is not None
        search = self._search_facets(request.options)
        search["variable_id"] = list(request.variables)
        file_start = (
            None if request.time.start.lower() == "earliest"
            else _date(request.time.start, end=False).isoformat()
        )
        file_end = (
            None if request.time.end.lower() == "latest"
            else _date(request.time.end, end=True).isoformat()
        )
        if str(search["table_id"]).lower().endswith("fx"):
            file_start = file_end = None
        selected = tuple(search["experiment_id"])
        applicable = tuple(
            experiment for experiment in selected
            if (
                experiment == "historical" and (file_start is None or file_start <= "2014-12-31")
                or experiment != "historical" and (file_end is None or file_end >= "2015-01-01")
            )
        )
        if not applicable:
            raise ConfigurationError("Selected CMIP6 experiments do not cover the requested dates")
        search["experiment_id"] = list(applicable)
        warnings = tuple(
            f"Omitting {experiment}: it does not overlap the requested dates."
            for experiment in selected if experiment not in applicable
        )
        unsupported = (
            file_start is not None and file_start < "2015-01-01" and "historical" not in selected
            or file_end is not None and file_end > "2014-12-31" and selected == ("historical",)
        )
        if unsupported:
            message = "Selected CMIP6 experiments do not cover the complete requested dates; historical ends in 2014 and SSPs start in 2015"
            if not request.allow_partial:
                raise ConfigurationError(message)
            warnings += ("Omitting dates outside experiment coverage. " + message,)
        try:
            with self._settings(module, request):
                catalog = module.ESGFCatalog().search(
                    quiet=True,
                    file_start=file_start,
                    file_end=file_end,
                    **search,
                )
        except Exception as exc:
            raise DownloadError(
                "CMIP6 ESGF catalogue search failed "
                f"({type(exc).__name__})"
            ) from exc
        frame = catalog.df
        if frame is None or len(frame) == 0:
            raise DownloadError("CMIP6 ESGF catalogue returned no matching datasets")
        advertised = set(zip(frame["experiment_id"], frame["variable_id"]))
        missing = sorted(
            f"{experiment}/{variable}" for experiment, variable in product(applicable, request.variables)
            if (experiment, variable) not in advertised
        )
        if missing:
            message = "CMIP6 variable(s) unavailable for this model/member/table: " + ", ".join(missing)
            if not request.allow_partial:
                raise ConfigurationError(message)
            warnings += ("Omitting " + message,)
        grids = tuple(sorted(str(value) for value in frame["grid_label"].dropna().unique()))
        if not grids:
            raise DownloadError("CMIP6 ESGF catalogue returned no grid label")
        if len(grids) > 1:
            raise ConfigurationError(
                "CMIP6 ESGF search returned multiple grids; select one of: "
                + ", ".join(grids)
            )
        return EsgfDiscovery(catalog, grids[0], len(frame), _catalog_identity(frame), applicable, warnings)

    def plan(self, request: DownloadRequest) -> DownloadPlan:
        self.validate(request)
        discovery = self._resolve_files(request, self._discover(request))
        self._resolved.clear()
        self._resolved[request.fingerprint] = (time.monotonic(), discovery)
        return DownloadPlan(
            dataset=self.spec.id,
            period_count=None,
            slice_count=None,
            details={
                "model": self.option(request, "model"),
                "experiments": discovery.experiments,
                "member": self.option(request, "member"),
                "grid": discovery.grid,
                "catalogue_results": discovery.result_count,
                "source_files": len(discovery.files or ()),
                "table": self.option(request, "table"),
                "prefer_streaming": True,
                "maximum_decoded_block_bytes": MAX_READ_BLOCK_BYTES,
            },
            warnings=discovery.warnings + (
                "ESGF may cache complete source files when no streaming asset is available.",
            ),
            source_identity=discovery.source_identity,
        )

    def _resolve_files(
        self, request: DownloadRequest, discovery: EsgfDiscovery,
        progress: ProgressCallback = null_progress, cancel: CancellationToken | None = None,
    ) -> EsgfDiscovery:
        if discovery.files is not None:
            return discovery
        token = cancel or CancellationToken()
        token.check()
        try:
            with self._settings(self._module(), request):
                catalog = discovery.catalog
                bounds = getattr(catalog, "file_start", None), getattr(catalog, "file_end", None)
                # SDK midnight bounds can exclude files on the inclusive final day.
                catalog.file_start = catalog.file_end = None
                try:
                    infos = catalog._get_file_info(quiet=True)
                finally:
                    catalog.file_start, catalog.file_end = bounds
        except CancelledError:
            raise
        except Exception as exc:
            raise DownloadError("Could not discover CMIP6 file replicas") from exc
        token.check()
        rows = {row["key"]: row for row in discovery.catalog.df.to_dict("records")}
        by_key: dict[str, list[Mapping[str, Any]]] = {}
        for info in infos:
            by_key.setdefault(info["key"], []).append(info)
        assert request.time is not None
        first = None if request.time.start.lower() == "earliest" else _date(request.time.start, end=False).isoformat()
        last = None if request.time.end.lower() == "latest" else _date(request.time.end, end=True).isoformat()
        static = str(self.option(request, "table")).lower().endswith("fx")
        warnings = list(discovery.warnings)
        resolved: list[Mapping[str, Any]] = []
        covered = set()
        with make_session(retries=1) as session:
            for key, row in rows.items():
                token.check()
                experiment = row["experiment_id"]
                if experiment not in discovery.experiments or row["variable_id"] not in request.variables:
                    continue
                start = max(first, "2015-01-01") if first and experiment != "historical" else first
                end = min(last, "2014-12-31") if last and experiment == "historical" else last

                def overlaps(info: Mapping[str, Any]) -> bool:
                    span = _file_dates(info)
                    return static or span is not None and (start is None or span[1] >= start) and (end is None or span[0] <= end)

                files = {str(info["path"]): dict(info) for info in by_key.get(key, ()) if overlaps(info)}
                if not _covers_dates(list(files.values()), start, end, static=static):
                    identifiers = row["id"] if isinstance(row["id"], (tuple, list, set)) else (row["id"],)
                    datasets = {str(value).split("|", 1)[0] for value in identifiers}
                    progress(ProgressEvent("download", f"Recovering file coverage for {experiment}/{row['variable_id']}"))
                    search = {
                        "source_id": row["source_id"], "experiment_id": experiment,
                        "variant_label": row["member_id"], "table_id": row["table_id"],
                        "variable_id": row["variable_id"], "grid_label": row["grid_label"],
                    }
                    for index, candidates in self._index_file_pages(
                        search, progress, token, session,
                    ):
                        token.check()
                        for info in candidates:
                            namespace = info["dataset_id"].split("|", 1)[0]
                            if namespace not in datasets or Path(info["path"]).parent != Path(*namespace.split(".")) or not overlaps(info):
                                continue
                            path = str(info["path"])
                            if path in files:
                                existing = files[path]
                                if (
                                    str(existing.get("checksum")).lower() != str(info["checksum"]).lower()
                                    or str(existing.get("checksum_type")).lower().replace("-", "") != str(info["checksum_type"]).lower().replace("-", "")
                                    or (existing.get("size") and int(existing["size"]) != int(info["size"]))
                                ):
                                    continue
                                for kind in ("Kerchunk", "CFA", "OPENDAP", "HTTPServer"):
                                    existing[kind] = list(dict.fromkeys([*existing.get(kind, ()), *info.get(kind, ())]))
                            else:
                                files[path] = {**info, "key": key}
                        if _covers_dates(list(files.values()), start, end, static=static):
                            warnings.append(f"Recovered date-overlapping files for {experiment}/{row['variable_id']} from {index}.")
                            break
                if _covers_dates(list(files.values()), start, end, static=static):
                    covered.add((experiment, row["variable_id"]))
                resolved.extend(files.values())
        token.check()
        missing = sorted(f"{experiment}/{name}" for experiment, name in product(discovery.experiments, request.variables) if (experiment, name) not in covered)
        if missing:
            message = f"CMIP6 file coverage is incomplete for {request.time.start} to {request.time.end}: " + ", ".join(missing)
            if not request.allow_partial:
                raise ConfigurationError(message + "; no climate data was downloaded")
            warnings.append(message + "; allowing explicitly requested partial coverage.")
        files = tuple(sorted(resolved, key=lambda info: (info["key"], str(info["path"]))))
        return replace(discovery, files=files, warnings=tuple(warnings), source_identity=_catalog_identity(discovery.catalog.df, files))

    @staticmethod
    def _spatial_selection(
        dataset: Any, request: DownloadRequest
    ) -> tuple[
        str,
        str,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        float,
    ]:
        latitude_name = _coordinate_name(dataset, "lat", "latitude")
        longitude_name = _coordinate_name(dataset, "lon", "longitude")
        latitudes = np.asarray(dataset[latitude_name].values, dtype="float64")
        source_longitudes = np.asarray(dataset[longitude_name].values, dtype="float64")
        if latitudes.ndim != 1 or source_longitudes.ndim != 1:
            raise DownloadError("CMIP6 ESGF currently requires a rectilinear latitude/longitude grid")
        longitudes = (source_longitudes + 180.0) % 360.0 - 180.0
        latitude_indices = _intersecting_indices(
            latitudes, request.bbox.south, request.bbox.north
        )
        longitude_indices = _intersecting_indices(
            longitudes, request.bbox.west, request.bbox.east
        )
        if latitude_indices.size == 0 or longitude_indices.size == 0:
            raise ConfigurationError("The CMIP6 ESGF extent contains no source grid cells")
        source_latitudes = latitudes[latitude_indices]
        selected_longitudes = longitudes[longitude_indices]
        target_latitudes, latitude_resolution = _target_axis(source_latitudes, latitudes)
        target_longitudes, longitude_resolution = _target_axis(
            selected_longitudes, longitudes
        )
        return (
            latitude_name,
            longitude_name,
            latitude_indices,
            longitude_indices,
            source_latitudes,
            selected_longitudes,
            target_latitudes,
            target_longitudes,
            latitude_resolution,
            longitude_resolution,
        )

    @staticmethod
    def _open_stream(url: str) -> Any:
        if urlsplit(url).path.endswith(".nc"):
            xr = require_module("xarray", "cmip6")
            # Keep indexing lazy so DAP receives only the requested point/window.
            return xr.open_dataset(url, engine="netcdf4", chunks=None, cache=False)
        # intake-esgf's small opener also understands its CFA/Kerchunk assets.
        from intake_esgf.catalog import _init_dataset

        return _init_dataset([url], chunks={})

    @staticmethod
    def _valid_source(path: Path, info: Mapping[str, Any]) -> bool:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rb") as handle:
            if not handle.read(8).startswith((b"CDF", b"\x89HDF\r\n\x1a\n")):
                return False
        if info.get("checksum"):
            algorithm = str(info.get("checksum_type") or "sha256").lower().replace("-", "")
            return checksum(path, algorithm) == str(info["checksum"]).lower()
        return not info.get("size") or path.stat().st_size == int(info["size"])

    def _open_asset(
        self, info: Mapping[str, Any], variable: str, request: DownloadRequest,
        progress: ProgressCallback, cancel: CancellationToken, session: Any,
    ) -> Any:
        cancel.check()
        relative = Path(str(info["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise DownloadError("ESGF returned an unsafe cache path")
        try:
            return self._open_replica(info, variable, request, progress, cancel, session)
        except DownloadError as exc:
            cancel.check()
            failures = [str(exc)]
        for alternate in self._alternate_replicas(info, progress, cancel, session):
            try:
                return self._open_replica(alternate, variable, request, progress, cancel, session)
            except DownloadError as exc:
                cancel.check()
                failures.append(str(exc))
        cancel.check()
        detail = "; ".join(dict.fromkeys(failures))
        raise DownloadError(
            f"No usable CMIP6 replica for {relative.name}: {detail}. "
            "Retry later or choose another model/member; no variable was silently omitted."
        )

    def _alternate_replicas(
        self, info: Mapping[str, Any], progress: ProgressCallback,
        cancel: CancellationToken, session: Any,
    ) -> Iterator[Mapping[str, Any]]:
        if not info.get("checksum"):
            return
        relative = Path(str(info["path"]))
        algorithm = str(info.get("checksum_type") or "sha256").lower().replace("-", "")
        kinds = ("Kerchunk", "CFA", "OPENDAP", "HTTPServer")
        seen = {(kind, url) for kind in kinds for url in info.get(kind, ())}
        for _, candidates in self._index_file_pages({"title": relative.name}, progress, cancel, session):
            links: dict[str, list[str]] = {}
            for candidate in candidates:
                if (
                    Path(candidate["path"]) != relative
                    or str(candidate["checksum"]).lower() != str(info["checksum"]).lower()
                    or str(candidate["checksum_type"]).lower().replace("-", "") != algorithm
                    or (info.get("size") and int(candidate["size"]) != int(info["size"]))
                ):
                    continue
                for kind in kinds:
                    for url in candidate.get(kind, ()):
                        if (kind, url) not in seen:
                            seen.add((kind, url))
                            links.setdefault(kind, []).append(url)
            if links:
                identity = {key: value for key, value in info.items() if key not in kinds}
                yield {**identity, **links}

    def _index_file_pages(
        self, search: Mapping[str, Any], progress: ProgressCallback,
        cancel: CancellationToken, session: Any,
    ) -> Iterator[tuple[str, list[dict[str, Any]]]]:
        from intake_esgf.base import get_content_path

        # Older catalogues are a last resort, never part of GUI variable discovery.
        for index in sorted(self._module().conf.get("solr_indices", {})):
            cancel.check()
            progress(ProgressEvent("download", f"Searching {index} for CMIP6 file records"))
            offset = 0
            while True:
                cancel.check()
                try:
                    with session.get(
                        f"https://{index}/esg-search/search",
                        params={
                            "format": "application/solr+json", "type": "File", "project": "CMIP6",
                            "distrib": "true", "retracted": "false",
                            "limit": 100, "offset": offset, **search,
                        },
                        timeout=(5, 10),
                    ) as response:
                        response.raise_for_status()
                        result = response.json()["response"]
                    docs = result["docs"]
                    total = int(result["numFound"])
                    if not isinstance(docs, list):
                        raise ValueError("Invalid ESGF file records")
                except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                    progress(ProgressEvent("warning", f"Catalogue {index} unavailable ({_failure_reason(exc)}); trying another"))
                    break
                candidates = []
                for doc in docs:
                    cancel.check()
                    try:
                        metadata = {
                            key: doc[key][0] if isinstance(doc[key], list) else doc[key]
                            for key in ("checksum", "checksum_type", "size")
                        }
                        path = get_content_path(doc)
                        if path.is_absolute() or ".." in path.parts or not metadata["checksum"] or int(metadata["size"]) <= 0:
                            continue
                        entries = doc["url"]
                    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
                        continue
                    if not isinstance(entries, list):
                        continue
                    links: dict[str, list[str]] = {}
                    for entry in entries:
                        if not isinstance(entry, str) or len(entry.split("|")) != 3:
                            continue
                        url, _, kind = entry.split("|")
                        try:
                            parsed = urlsplit(url)
                        except ValueError:
                            continue
                        if kind not in {"Kerchunk", "CFA", "OPENDAP", "HTTPServer"} or parsed.scheme not in {"http", "https"} or not parsed.hostname:
                            continue
                        if kind == "OPENDAP" and parsed.path.endswith(".html"):
                            url = urlunsplit(parsed._replace(path=parsed.path[:-5]))
                        links.setdefault(kind, []).append(url)
                    if links:
                        candidates.append({
                            **metadata, "path": path,
                            "dataset_id": str(doc.get("dataset_id") or ".".join(path.parent.parts)),
                            **links,
                        })
                if candidates:
                    yield index, candidates
                offset += len(docs)
                if not docs or offset >= total:
                    break

    def _open_replica(
        self, info: Mapping[str, Any], variable: str, request: DownloadRequest,
        progress: ProgressCallback, cancel: CancellationToken, session: Any,
    ) -> Any:
        cancel.check()
        xr = require_module("xarray", "cmip6")
        relative = Path(str(info["path"]))
        path = cache_root(request) / self.spec.id / relative
        if self._valid_source(path, info):
            return xr.open_dataset(path, chunks=None, cache=False)
        failures = []
        for kind in ("Kerchunk", "CFA", "OPENDAP"):
            urls = sorted(info.get(kind, ()), key=lambda u: (
                urlsplit(u).hostname not in self._preferred_hosts,
            ))
            for url in urls:
                cancel.check()
                host = urlsplit(url).hostname or "unknown host"
                failure = self._failed_streams.get(url)
                if failure is not None and time.monotonic() - failure[0] < 300:
                    failures.append(f"{host} {kind}: {failure[1]} (recent failure)")
                    continue
                dataset = None
                try:
                    if kind == "OPENDAP":
                        parsed = urlsplit(url)
                        probe = urlunsplit(parsed._replace(path=parsed.path + ".dds"))
                        # HEAD may falsely report 200 for missing ESGF files.
                        with session.get(probe, stream=True, timeout=(5, 10)) as response:
                            response.raise_for_status()
                            if b"Dataset" not in response.raw.read(512, decode_content=True):
                                raise DownloadError("Invalid OPeNDAP metadata response")
                    dataset = self._open_stream(url)
                    if variable not in dataset:
                        raise DownloadError("Replica does not contain the requested variable")
                    # Check one value, not just metadata: some nodes serve DDS but fail DODS.
                    dataset[variable].isel({d: 0 for d in dataset[variable].dims}).load()
                    if kind != "OPENDAP":
                        dataset.attrs["streaming_link"] = url
                    if host not in self._preferred_hosts:
                        self._preferred_hosts.append(host)
                        self._preferred_hosts = self._preferred_hosts[-8:]
                    progress(ProgressEvent("download", f"Streaming {relative.name} from {host}"))
                    return dataset
                except CancelledError:
                    if dataset is not None:
                        dataset.close()
                    raise
                except Exception as exc:
                    if dataset is not None:
                        dataset.close()
                    reason = _failure_reason(exc)
                    failures.append(f"{host} {kind}: {reason}")
                    self._failed_streams[url] = (time.monotonic(), reason)
                    while len(self._failed_streams) > 128:
                        self._failed_streams.popitem(last=False)
                    progress(ProgressEvent("download", f"Replica {host} {kind} unavailable ({reason}); trying another"))

        urls = list(info.get("HTTPServer", ()))
        urls.sort(key=lambda u: (urlsplit(u).hostname not in self._preferred_hosts, not u.startswith("https:")))
        for url in urls:
            cancel.check()
            host = urlsplit(url).hostname or "unknown host"
            size = f"{int(info['size']) / 1024**2:.1f} MiB" if info.get("size") else "size unknown"
            progress(ProgressEvent(
                "warning", f"Streaming unavailable; downloading complete source file {relative.name} "
                f"({size}) from {host} into the cache",
            ))
            try:
                with atomic_path(path) as temporary:
                    stream_download(
                        url, temporary, session=session, progress=progress, cancel=cancel,
                        expected_size=None if info.get("checksum") else info.get("size"),
                        timeout=(10, 60), resume_path=path,
                    )
                    if not self._valid_source(temporary, info):
                        raise DownloadError("Source file failed NetCDF/checksum validation")
                return xr.open_dataset(path, chunks=None, cache=False)
            except CancelledError:
                raise
            except Exception as exc:
                reason = _failure_reason(exc)
                failures.append(f"{host} HTTPServer: {reason}")
                progress(ProgressEvent("download", f"Replica {host} HTTPServer unavailable ({reason}); trying another"))
        detail = "; ".join(dict.fromkeys(failures)) or "no accessible links advertised"
        raise DownloadError(detail)

    def _datasets(
        self, request: DownloadRequest, discovery: EsgfDiscovery,
        progress: ProgressCallback, cancel: CancellationToken,
    ) -> Iterator[Any]:
        discovery = self._resolve_files(request, discovery, progress, cancel)
        infos = discovery.files or ()
        rows = {row["key"]: row for row in discovery.catalog.df.to_dict("records")}
        seen_links = set()
        with make_session(retries=1) as session:
            for info in sorted(infos, key=lambda item: (item["key"], str(item["path"]))):
                cancel.check()
                key = info["key"]
                row = rows[key]
                try:
                    dataset = self._open_asset(info, row["variable_id"], request, progress, cancel, session)
                except DownloadError as exc:
                    if not request.allow_partial:
                        raise
                    progress(ProgressEvent("warning", f"Omitting {row['experiment_id']}/{row['variable_id']}: {exc}"))
                    continue
                try:
                    link = dataset.attrs.get("streaming_link")
                    if link is not None and (key, link) in seen_links:
                        continue
                    if link is not None:
                        seen_links.add((key, link))
                    dataset.attrs.update({k: row[k] for k in (
                        "source_id", "experiment_id", "member_id", "table_id", "grid_label",
                    )})
                    yield dataset
                finally:
                    dataset.close()

    def slices(
        self,
        request: DownloadRequest,
        workspace: Path,
        progress: ProgressCallback,
        cancel: CancellationToken,
    ) -> Iterator[RasterBlock | RasterSlice]:
        self.validate(request)
        cached = self._resolved.pop(request.fingerprint, None)
        discovery = (
            cached[1]
            if cached is not None and time.monotonic() - cached[0] <= 300
            else self._resolve_files(request, self._discover(request), progress, cancel)
        )
        progress(ProgressEvent("download", "Resolving CMIP6 ESGF streaming or cached assets"))
        cancel.check()
        for warning in discovery.warnings:
            progress(ProgressEvent("warning", warning))
        datasets = self._datasets(request, discovery, progress, cancel)
        seen: set[tuple[str, str]] = set()
        last_times: dict[tuple[str, str], Any] = {}
        try:
            cancel.check()
            for dataset in datasets:
                experiment = str(dataset.attrs.get("experiment_id", discovery.experiments[0]))
                available = [name for name in request.variables if name in dataset]
                if not available:
                    continue
                (
                    latitude_name,
                    longitude_name,
                    latitude_indices,
                    longitude_indices,
                    source_latitudes,
                    source_longitudes,
                    latitudes,
                    longitudes,
                    latitude_resolution,
                    longitude_resolution,
                ) = self._spatial_selection(dataset, request)
                for name in available:
                    data = dataset[name]
                    if not {latitude_name, longitude_name}.issubset(data.dims):
                        raise ConfigurationError(
                            f"CMIP6 variable {name} has no spatial raster grid; "
                            "only geographic fields can be written as GeoTIFF/CF raster NetCDF"
                        )
                    assert request.time is not None
                    start = None if request.time.start.lower() == "earliest" else request.time.start
                    end = None if request.time.end.lower() == "latest" else request.time.end
                    if "time" in data.dims:
                        data = data.sel(time=slice(start, end))
                        if data.sizes["time"] == 0:
                            continue
                        timestamps = data["time"].values
                        previous = last_times.get((experiment, name))
                        if np.any(timestamps[1:] <= timestamps[:-1]) or (
                            previous is not None and timestamps[0] <= previous
                        ):
                            raise DownloadError(f"CMIP6 ESGF returned duplicate times for {experiment}/{name}")
                        last_times[(experiment, name)] = timestamps[-1]
                    elif (experiment, name) in seen:
                        raise DownloadError(f"CMIP6 ESGF returned duplicate fixed fields for {experiment}/{name}")
                    data = data.isel(
                        {
                            latitude_name: latitude_indices,
                            longitude_name: longitude_indices,
                        }
                    ).assign_coords(
                        {
                            latitude_name: source_latitudes,
                            longitude_name: source_longitudes,
                        }
                    )
                    dimensions = {
                        "model": self.option(request, "model"),
                        "experiment": experiment,
                        "member": self.option(request, "member"),
                        "grid": discovery.grid,
                    }
                    extra = [d for d in data.dims if d not in {"time", latitude_name, longitude_name}]
                    for indices in product(*(range(data.sizes[d]) for d in extra)):
                        cancel.check()
                        selected = dict(zip(extra, indices))
                        level_dimensions = {
                            d: np.asarray(data[d].values[index]).item() if d in data.coords else index
                            for d, index in selected.items()
                        }
                        dimension_attrs = {
                            d: {
                                key: value for key, value in data[d].attrs.items()
                                if key in {"units", "standard_name", "long_name", "positive", "axis"}
                            }
                            for d in extra if d in data.coords
                        }
                        yield from self._raster_blocks(
                            data.isel(selected),
                            name,
                            {**dimensions, **level_dimensions},
                            dimension_attrs,
                            latitude_name,
                            longitude_name,
                            latitudes,
                            longitudes,
                            latitude_resolution,
                            longitude_resolution,
                            workspace,
                            progress,
                            cancel,
                        )
                    seen.add((experiment, name))
        finally:
            close = getattr(datasets, "close", None)
            if close:
                close()
        missing = sorted(f"{experiment}/{name}" for experiment, name in product(discovery.experiments, request.variables) if (experiment, name) not in seen)
        if missing:
            message = "CMIP6 ESGF retrieval is missing: " + ", ".join(missing)
            if not request.allow_partial:
                raise DownloadError(message)
            progress(ProgressEvent("warning", message))

    @staticmethod
    def _raster_blocks(
        data: Any,
        name: str,
        dimensions: dict[str, Any],
        dimension_attrs: dict[str, Any],
        latitude_name: str,
        longitude_name: str,
        latitudes: np.ndarray,
        longitudes: np.ndarray,
        latitude_resolution: float,
        longitude_resolution: float,
        workspace: Path,
        progress: ProgressCallback,
        cancel: CancellationToken,
    ) -> Iterator[RasterBlock | RasterSlice]:
        temporal = "time" in data.dims
        times = tuple(data["time"].values) if temporal else ()
        if temporal and not times:
            raise DownloadError(f"CMIP6 ESGF returned no requested times for {name}")
        attrs = {
            **data.attrs,
            "_FillValue": NODATA,
            "source": "CMIP6 ESGF",
            "dimension_attrs": dimension_attrs,
        }
        # xarray has decoded packed source values already.
        attrs.pop("scale_factor", None)
        attrs.pop("add_offset", None)
        if temporal:
            attrs["calendar"] = str(
                data["time"].encoding.get("calendar", getattr(times[0], "calendar", "standard"))
            )
        transform = from_origin(
            float(longitudes[0] - longitude_resolution / 2),
            float(latitudes[-1] + latitude_resolution / 2),
            longitude_resolution,
            latitude_resolution,
        )
        for start, end in _block_ranges(len(times) if temporal else 1, latitudes.size * longitudes.size):
            cancel.check()
            progress(ProgressEvent("download", f"Reading CMIP6 ESGF {name} steps {start + 1}-{end}"))
            block = data.isel(time=slice(start, end)) if temporal else data
            for axis, target in ((latitude_name, latitudes), (longitude_name, longitudes)):
                if not np.allclose(block[axis].values, target):
                    # Regularize only this block, without loading the complete level/time cube.
                    block = block.reindex({axis: target}, method="nearest")
                    attrs["spatial_resampling"] = "nearest"
            expected = (end - start, latitudes.size, longitudes.size)
            path = workspace / f"{safe_component(name)}_{start}_{end}.tif"
            key = json.dumps([dimensions, [str(value) for value in times[start:end]], tuple(transform)], sort_keys=True, default=str)
            try:
                if not restore_raster(path, expected, key=key):
                    order = ("time", latitude_name, longitude_name) if temporal else (latitude_name, longitude_name)
                    try:
                        values = np.asanyarray(block.transpose(*order).values)
                    except Exception as exc:
                        raise DownloadError(f"Could not read CMIP6 ESGF {name} block") from exc
                    if np.ma.isMaskedArray(values):
                        values = values.filled(np.nan)
                    values = np.asarray(values, dtype="float32")
                    if not temporal:
                        values = values[None, ...]
                    if values.shape != expected:
                        raise OutputError(f"CMIP6 ESGF {name} returned shape {values.shape}; expected {expected}")
                    with rasterio.open(
                        path, "w", driver="GTiff", width=expected[2], height=expected[1],
                        count=expected[0], dtype="float32", crs="EPSG:4326", transform=transform,
                        nodata=NODATA, tiled=True, blockxsize=256, blockysize=256,
                        compress="deflate", predictor=3, bigtiff="IF_SAFER",
                    ) as target:
                        for band, layer in enumerate(values, 1):
                            cancel.check()
                            target.write(np.flipud(np.where(np.isfinite(layer), layer, NODATA)), band)
                    del values
                    save_checkpoint(path, key=key)
                if temporal:
                    yield RasterBlock(name, path, times[start:end], dimensions=dimensions, attrs=attrs)
                else:
                    yield RasterSlice(name, path, dimensions=dimensions, attrs=attrs)
            finally:
                path.unlink(missing_ok=True)

    def manifest_metadata(self, request: DownloadRequest, plan: DownloadPlan) -> dict[str, Any]:
        metadata = dict(super().manifest_metadata(request, plan))
        metadata.update(
            service="intake-esgf",
            project="CMIP6",
            table=self.option(request, "table"),
            model=self.option(request, "model"),
            experiments=_experiments(self.option(request, "experiment")),
            member=self.option(request, "member"),
            grid=plan.details.get("grid"),
        )
        return metadata


__all__ = ["Cmip6EsgfProvider"]
