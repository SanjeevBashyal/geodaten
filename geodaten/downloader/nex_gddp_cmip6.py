"""NASA NEX-GDDP-CMIP6 subsets with an anonymous AWS archive fallback."""

from __future__ import annotations

import calendar
import hashlib
import json
import re
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from time import sleep
from typing import Any
from urllib.parse import urlencode, urljoin
from xml.etree import ElementTree

import requests

from geodaten.common.errors import ConfigurationError, DownloadError
from geodaten.common.gdal import require_commands, run
from geodaten.common.io import (
    atomic_path,
    available_bytes,
    cache_root,
    checksum,
    make_session,
    safe_component,
    stream_download,
    write_json_atomic,
)
from geodaten.common.models import (
    DatasetSpec,
    DownloadPlan,
    DownloadRequest,
    OptionSpec,
    RasterSlice,
    VariableSpec,
)
from geodaten.common.progress import CancellationToken, ProgressCallback, ProgressEvent
from geodaten.common.resume import restore_checkpoint, save_checkpoint
from geodaten.downloader.base import Provider, require_module


THREDDS_ROOT = "https://ds.nccs.nasa.gov/thredds"
CATALOG_ROOT = f"{THREDDS_ROOT}/catalog/AMES/NEX/GDDP-CMIP6/catalog.xml"
AWS_ROOT = "https://nex-gddp-cmip6.s3.us-west-2.amazonaws.com"
AWS_PREFIX = "NEX-GDDP-CMIP6"
_XLINK = "{http://www.w3.org/1999/xlink}"
DATASET_START = date(1950, 1, 1)
DATASET_END = date(2100, 12, 31)
SCENARIO_PERIODS = {
    "historical": (DATASET_START, date(2014, 12, 31)),
    "ssp126": (date(2015, 1, 1), DATASET_END),
    "ssp245": (date(2015, 1, 1), DATASET_END),
    "ssp370": (date(2015, 1, 1), DATASET_END),
    "ssp585": (date(2015, 1, 1), DATASET_END),
}
NEX_MODELS = (
    "ACCESS-CM2",
    "ACCESS-ESM1-5",
    "BCC-CSM2-MR",
    "CESM2",
    "CESM2-WACCM",
    "CMCC-CM2-SR5",
    "CMCC-ESM2",
    "CNRM-CM6-1",
    "CNRM-ESM2-1",
    "CanESM5",
    "EC-Earth3",
    "EC-Earth3-Veg-LR",
    "FGOALS-g3",
    "GFDL-CM4",
    "GFDL-CM4_gr2",
    "GFDL-ESM4",
    "GISS-E2-1-G",
    "HadGEM3-GC31-LL",
    "HadGEM3-GC31-MM",
    "IITM-ESM",
    "INM-CM4-8",
    "INM-CM5-0",
    "IPSL-CM6A-LR",
    "KACE-1-0-G",
    "KIOST-ESM",
    "MIROC-ES2L",
    "MIROC6",
    "MPI-ESM1-2-HR",
    "MPI-ESM1-2-LR",
    "MRI-ESM2-0",
    "NESM3",
    "NorESM2-LM",
    "NorESM2-MM",
    "TaiESM1",
    "UKESM1-0-LL",
)


@dataclass(frozen=True)
class NexAsset:
    """One actual annual file advertised by THREDDS or AWS."""

    model: str
    scenario: str
    variant: str
    variable: str
    year: int
    grid: str
    url_path: str
    version: str = ""
    size: int | None = None
    etag: str = ""
    backend: str = "ncss"


@dataclass(frozen=True)
class NexSubsetJob:
    asset: NexAsset
    start: date
    end: date


class _NcssError(DownloadError):
    def __init__(self, message: str, *, retryable: bool = False, can_split: bool = False):
        super().__init__(message)
        self.retryable = retryable
        self.can_split = can_split


def _values(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        parts = (part.strip() for part in value.replace("/", ",").split(","))
        return tuple(dict.fromkeys(part for part in parts if part))
    if isinstance(value, Sequence):
        return tuple(dict.fromkeys(str(part).strip() for part in value if str(part).strip()))
    return (str(value).strip(),) if value is not None else ()


def _date(value: str, *, name: str, end: bool = False) -> date:
    if re.fullmatch(r"\d{4}", value):
        return date(int(value), 12 if end else 1, 31 if end else 1)
    if re.fullmatch(r"\d{4}-\d{2}", value):
        year, month = map(int, value.split("-"))
        try:
            return date(year, month, calendar.monthrange(year, month)[1] if end else 1)
        except ValueError as exc:
            raise ConfigurationError(f"{name} contains an invalid month") from exc
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ConfigurationError(
            f"{name} must be 'earliest', 'latest', YYYY, YYYY-MM, or YYYY-MM-DD"
        ) from exc


def _merge_periods(periods: Sequence[tuple[date, date]]) -> tuple[tuple[date, date], ...]:
    merged: list[tuple[date, date]] = []
    for start, end in sorted(periods):
        if merged and start <= merged[-1][1] + timedelta(days=1):
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _omitted_periods(
    start: date, end: date, coverage: Sequence[tuple[date, date]]
) -> tuple[tuple[date, date], ...]:
    omitted: list[tuple[date, date]] = []
    cursor = start
    for covered_start, covered_end in _merge_periods(coverage):
        if covered_end < cursor or covered_start > end:
            continue
        if covered_start > cursor:
            omitted.append((cursor, min(end, covered_start - timedelta(days=1))))
        cursor = max(cursor, covered_end + timedelta(days=1))
        if cursor > end:
            break
    if cursor <= end:
        omitted.append((cursor, end))
    return tuple(omitted)


def _requested_period(
    request: DownloadRequest, scenarios: Sequence[str]
) -> tuple[date, date, dict[str, tuple[date, date] | None], tuple[str, ...]]:
    """Resolve nominal v2 coverage without silently clipping explicit bounds."""

    assert request.time is not None
    periods = [SCENARIO_PERIODS[scenario] for scenario in scenarios]
    start = min(item[0] for item in periods) if request.time.start == "earliest" else _date(
        request.time.start, name="Temporal start"
    )
    end = max(item[1] for item in periods) if request.time.end == "latest" else _date(
        request.time.end, name="Temporal end", end=True
    )
    if end < start:
        raise ConfigurationError("Temporal end must not be before start")
    intersections = {
        scenario: (
            max(start, SCENARIO_PERIODS[scenario][0]),
            min(end, SCENARIO_PERIODS[scenario][1]),
        )
        for scenario in scenarios
    }
    applicable = {
        scenario: period if period[0] <= period[1] else None
        for scenario, period in intersections.items()
    }
    coverage = [period for period in applicable.values() if period is not None]
    omitted = _omitted_periods(start, end, coverage)
    labels = tuple(f"{left.isoformat()}..{right.isoformat()}" for left, right in omitted)
    if omitted and not request.allow_partial:
        raise ConfigurationError(
            "Selected NEX scenarios do not cover requested interval(s): " + ", ".join(labels)
        )
    warnings = tuple(f"Omitting unsupported NEX interval {label}." for label in labels)
    return start, end, applicable, warnings


def _catalog_refs(xml: bytes | str, catalog_url: str) -> dict[str, str]:
    """Return catalog-reference titles and their absolute URLs."""

    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise DownloadError(f"THREDDS returned an invalid catalog: {catalog_url}") from exc
    result: dict[str, str] = {}
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "catalogRef":
            continue
        title = (element.get(f"{_XLINK}title") or element.get("name") or "").strip()
        href = (element.get(f"{_XLINK}href") or "").strip()
        if title and href:
            result[title] = urljoin(catalog_url, href)
    return result


def _size_bytes(element: ElementTree.Element) -> int | None:
    for child in element:
        if child.tag.rsplit("}", 1)[-1] != "dataSize" or not child.text:
            continue
        units = child.get("units", "bytes").lower()
        factors = {
            "bytes": 1,
            "kbytes": 1_000,
            "mbytes": 1_000_000,
            "gbytes": 1_000_000_000,
            "kib": 1 << 10,
            "mib": 1 << 20,
            "gib": 1 << 30,
        }
        try:
            return int(float(child.text.strip()) * factors.get(units, 1))
        except ValueError:
            return None
    return None


def parse_asset_catalog(
    xml: bytes | str,
    *,
    model: str,
    scenario: str,
    variant: str,
    variable: str,
) -> tuple[NexAsset, ...]:
    """Parse file names, including their real grid label, without guessing URLs."""

    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise DownloadError("THREDDS returned an invalid variable catalog") from exc
    found: list[NexAsset] = []
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "dataset":
            continue
        url_path = (element.get("urlPath") or "").strip()
        name = (element.get("name") or Path(url_path).name).strip()
        asset = _asset_from_name(
            name, url_path.lstrip("/"), model=model, scenario=scenario,
            variant=variant, variable=variable, size=_size_bytes(element),
        )
        if url_path and asset is not None:
            found.append(asset)
    return tuple(sorted(found, key=lambda asset: (asset.year, _version_key(asset.version), asset.grid)))


def _asset_from_name(
    name: str, url_path: str, *, model: str, scenario: str, variant: str, variable: str,
    size: int | None = None, etag: str = "", backend: str = "ncss",
) -> NexAsset | None:
    match = re.fullmatch(
        rf"{re.escape(variable)}_day_(?P<model>.+?)_{re.escape(scenario)}_"
        rf"{re.escape(variant)}_(?P<grid>[^_]+)_(?P<year>\d{{4}})"
        rf"(?:_(?P<version>v\d+(?:\.\d+)*))?\.nc",
        name,
    )
    if not match or model not in {match.group("model"), f"{match.group('model')}_{match.group('grid')}"}:
        return None
    return NexAsset(
        model, scenario, variant, variable, int(match.group("year")), match.group("grid"),
        url_path, match.group("version") or "", size, etag, backend,
    )


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(map(int, version.removeprefix("v").split("."))) if version else (0,)


def aws_key(asset: NexAsset) -> str:
    name = Path(asset.url_path).name
    parsed = _asset_from_name(
        name, name, model=asset.model, scenario=asset.scenario,
        variant=asset.variant, variable=asset.variable,
    )
    if parsed is None or (parsed.year, parsed.grid, parsed.version) != (asset.year, asset.grid, asset.version):
        raise DownloadError("Cannot map the selected NEX file/version to AWS")
    parts = (asset.model, asset.scenario, asset.variant, asset.variable, name)
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", part) for part in parts):
        raise DownloadError("NEX returned an unsafe source path")
    return "/".join((AWS_PREFIX, *parts))


def subset_jobs(
    assets: Sequence[NexAsset], start: date, end: date, *, allow_partial: bool = False
) -> tuple[NexSubsetJob, ...]:
    """Intersect exact request dates with advertised annual files."""

    if end < start:
        raise ConfigurationError("Temporal end must not be before start")
    by_year: dict[int, list[NexAsset]] = {}
    for asset in assets:
        by_year.setdefault(asset.year, []).append(asset)
    jobs: list[NexSubsetJob] = []
    missing: list[int] = []
    for year in range(start.year, end.year + 1):
        candidates = by_year.get(year, [])
        if not candidates:
            missing.append(year)
            continue
        # Prefer the newest advertised version, but never choose ambiguously
        # between two grids carrying the same newest version.
        newest = max((asset.version for asset in candidates), key=_version_key, default="")
        selected = [asset for asset in candidates if asset.version == newest]
        grids = {asset.grid for asset in selected}
        if len(grids) != 1:
            raise DownloadError(
                f"THREDDS advertises ambiguous grids for {year}: {', '.join(sorted(grids))}"
            )
        asset = selected[-1]
        jobs.append(
            NexSubsetJob(
                asset=asset,
                start=max(start, date(year, 1, 1)),
                end=min(end, date(year, 12, 31)),
            )
        )
    if missing and not allow_partial:
        shown = ", ".join(map(str, missing[:8]))
        if len(missing) > 8:
            shown += ", ..."
        raise DownloadError(f"NEX-GDDP-CMIP6 catalog is missing requested year(s): {shown}")
    return tuple(jobs)


def ncss_query_url(
    job: NexSubsetJob, request: DownloadRequest, *, root: str = THREDDS_ROOT,
    accept: str = "netcdf4",
) -> str:
    if request.bbox.crosses_antimeridian:
        raise ConfigurationError("NEX NCSS subsets cannot safely cross the antimeridian")
    base = f"{root.rstrip('/')}/ncss/grid/{job.asset.url_path}"
    parameters = {
        "var": job.asset.variable,
        "north": f"{request.bbox.north:g}",
        "south": f"{request.bbox.south:g}",
        "west": f"{request.bbox.west:g}",
        "east": f"{request.bbox.east:g}",
        # Apply stride locally so NCSS and AWS failover share the same grid origin.
        "horizStride": "1",
        "accept": accept,
        "addLatLon": "true",
    }
    if job.start == date(job.asset.year, 1, 1) and job.end == date(job.asset.year, 12, 31):
        parameters["time"] = "all"
    else:
        parameters["time_start"] = f"{job.start.isoformat()}T12:00:00Z"
        parameters["time_end"] = f"{job.end.isoformat()}T12:00:00Z"
    return base + "?" + urlencode(parameters)


def _split_job(job: NexSubsetJob) -> tuple[NexSubsetJob, ...]:
    if job.start == job.end:
        return ()
    if job.start.month == job.end.month:
        middle = job.start + (job.end - job.start) // 2
        return replace(job, end=middle), replace(job, start=middle + timedelta(days=1))
    result = []
    start = job.start
    while start <= job.end:
        end = min(job.end, date(start.year, start.month, calendar.monthrange(start.year, start.month)[1]))
        result.append(replace(job, start=start, end=end))
        start = end + timedelta(days=1)
    return tuple(result)


def _magic_is_netcdf(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            magic = handle.read(8)
        return (
            magic.startswith(b"CDF\x01")
            or magic.startswith(b"CDF\x02")
            or magic.startswith(b"CDF\x05")
            or magic.startswith(b"\x89HDF\r\n\x1a\n")
        )
    except OSError:
        return False


def _calendar_date(value: Any) -> tuple[int, int, int]:
    return int(value.year), int(value.month), int(value.day)


def validate_ncss_subset(
    path: Path, job: NexSubsetJob, *, allow_partial: bool = False
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    _bands, values, attrs = validate_nex_source(path, job, allow_partial=allow_partial)
    return values, attrs


def validate_nex_source(
    path: Path, job: NexSubsetJob, *, allow_partial: bool = False, full_source: bool = False,
) -> tuple[tuple[int, ...], tuple[Any, ...], dict[str, Any]]:
    """Validate the payload and return only its small time axis and attributes."""

    require_module("netCDF4", "netcdf")
    if not _magic_is_netcdf(path):
        raise DownloadError(f"NEX response is not a NetCDF file: {path.name}")
    from netCDF4 import Dataset, num2date

    try:
        with Dataset(path) as dataset:
            if job.asset.variable not in dataset.variables:
                raise DownloadError(
                    f"NEX response does not contain variable {job.asset.variable!r}"
                )
            variable = dataset.variables[job.asset.variable]
            if "time" not in variable.dimensions or "time" not in dataset.variables:
                raise DownloadError("NEX response has no time dimension")
            time = dataset.variables["time"]
            units = getattr(time, "units", "")
            calendar = getattr(time, "calendar", "standard")
            if not units:
                raise DownloadError("NEX response time coordinate has no units")
            values = tuple(
                num2date(
                    time[:],
                    units=units,
                    calendar=calendar,
                    only_use_cftime_datetimes=True,
                )
            )
            axis = variable.dimensions.index("time")
            if variable.shape[axis] != len(values) or not values:
                raise DownloadError("NEX response contains no complete daily slices")
            attrs = {name: variable.getncattr(name) for name in variable.ncattrs()}
            attrs["calendar"] = calendar
            if full_source:
                expected_model = job.asset.model.removesuffix("_" + job.asset.grid)
                for key, expected in (
                    ("source_id", expected_model), ("experiment_id", job.asset.scenario),
                    ("variant_label", job.asset.variant), ("grid_label", job.asset.grid),
                ):
                    if key in dataset.ncattrs() and str(dataset.getncattr(key)) != expected:
                        raise DownloadError(f"AWS NEX source has a mismatched {key}")
                version = str(getattr(dataset, "version", "")).removeprefix("v")
                if job.asset.version and version != job.asset.version.removeprefix("v"):
                    raise DownloadError("AWS NEX source does not match the selected version")
    except DownloadError:
        raise
    except Exception as exc:
        raise DownloadError(f"Could not validate NEX response {path.name}: {exc}") from exc

    expected_start = (job.start.year, job.start.month, job.start.day)
    expected_end = (job.end.year, job.end.month, job.end.day)
    bands = tuple(range(1, len(values) + 1))
    if full_source:
        if any(value.year != job.asset.year for value in values):
            raise DownloadError("AWS NEX source contains dates outside the selected year")
        selected = [
            (band, value) for band, value in zip(bands, values)
            if expected_start <= _calendar_date(value) <= expected_end
        ]
        if not selected:
            raise DownloadError("AWS NEX source has no requested dates")
        bands, values = tuple(band for band, _ in selected), tuple(value for _, value in selected)
    actual_start = _calendar_date(values[0])
    actual_end = _calendar_date(values[-1])
    if any(
        int(getattr(value, "hour", -1)) != 12
        or int(getattr(value, "minute", -1)) != 0
        or int(getattr(value, "second", -1)) != 0
        for value in values
    ):
        raise DownloadError("NEX response contains a timestamp that is not at 12:00:00")
    if actual_start < expected_start or actual_end > expected_end:
        raise DownloadError("NEX response contains dates outside the requested annual subset")
    gaps = []
    for previous, current in zip(values, values[1:]):
        try:
            difference = current - previous
            if difference <= timedelta(0):
                raise DownloadError("NEX response time axis is duplicate or out of order")
            if difference != timedelta(days=1):
                gaps.append((previous, current))
        except DownloadError:
            raise
        except (TypeError, ValueError) as exc:
            raise DownloadError("NEX response time axis cannot be validated") from exc
    if not allow_partial and (
        actual_start != expected_start or actual_end != expected_end or gaps
    ):
        raise DownloadError(
            "NEX response is temporally incomplete: "
            f"requested {job.start}..{job.end}, received "
            f"{values[0]}..{values[-1]} with {len(gaps)} gap(s)"
        )
    return bands, values, attrs


def _missing_subset_periods(
    job: NexSubsetJob, values: Sequence[Any]
) -> tuple[tuple[date, date], ...]:
    received = {date(*_calendar_date(value)) for value in values}
    missing: list[tuple[date, date]] = []
    current = job.start
    while current <= job.end:
        if current not in received:
            missing.append((current, current))
        current += timedelta(days=1)
    return _merge_periods(missing)


class NexGddpProvider(Provider):
    spec = DatasetSpec(
        id="nex_gddp_cmip6",
        title="NASA NEX-GDDP-CMIP6",
        summary="Daily, 0.25 degree statistically downscaled CMIP6 climate projections.",
        group="Climate",
        variables=(
            VariableSpec("hurs", "Near-surface relative humidity", "%", "relative_humidity"),
            VariableSpec("huss", "Near-surface specific humidity", "1", "specific_humidity"),
            VariableSpec("pr", "Precipitation", "kg m-2 s-1", "precipitation_flux"),
            VariableSpec("rlds", "Surface downwelling longwave radiation", "W m-2"),
            VariableSpec("rsds", "Surface downwelling shortwave radiation", "W m-2"),
            VariableSpec("sfcWind", "Near-surface wind speed", "m s-1", "wind_speed"),
            VariableSpec("tas", "Near-surface air temperature", "K", "air_temperature"),
            VariableSpec("tasmax", "Daily maximum air temperature", "K", "air_temperature"),
            VariableSpec("tasmin", "Daily minimum air temperature", "K", "air_temperature"),
        ),
        options=(
            OptionSpec(
                "model",
                "Climate model",
                default="ACCESS-CM2",
                choices=NEX_MODELS,
                required=True,
                description="Model directory advertised by the NEX THREDDS catalogue.",
            ),
            OptionSpec(
                "scenario",
                "Scenario",
                default=("historical",),
                choices=("historical", "ssp126", "ssp245", "ssp370", "ssp585"),
                required=True,
                multiple=True,
            ),
            OptionSpec(
                "variant",
                "Ensemble variant",
                default=("r1i1p1f1",),
                required=True,
                multiple=True,
            ),
            OptionSpec(
                "horizontal_stride",
                "Horizontal stride",
                kind="integer",
                default=1,
                description="Grid stride; 1 preserves the native 0.25 degree grid.",
            ),
            OptionSpec(
                "allow_full_download",
                "Allow full-global AWS downloads",
                kind="bool",
                default=False,
                description="If spatial subsets fail, allow large complete annual files to be cached and cropped locally.",
            ),
        ),
        source_url="https://www.nccs.nasa.gov/data-collections/nex-gddp-cmip6/",
        citation="Thrasher et al. (2022), NASA Global Daily Downscaled Projections, CMIP6.",
        license="CC0-1.0",
    )

    def __init__(self, *, catalog_root: str = CATALOG_ROOT) -> None:
        self.catalog_root = catalog_root
        self._resolved: dict[
            str, tuple[tuple[NexSubsetJob, ...], tuple[str, ...]]
        ] = {}

    def validate(self, request: DownloadRequest) -> None:
        super().validate(request)
        if request.bbox.crosses_antimeridian:
            raise ConfigurationError("NEX-GDDP-CMIP6 does not support antimeridian-crossing subsets")
        if request.bbox.south < -60:
            raise ConfigurationError("NEX-GDDP-CMIP6 latitude coverage starts at 60 degrees south")
        try:
            stride = int(self.option(request, "horizontal_stride"))
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("horizontal_stride must be a positive integer") from exc
        if stride < 1:
            raise ConfigurationError("horizontal_stride must be a positive integer")
        if not isinstance(self.option(request, "allow_full_download"), bool):
            raise ConfigurationError("allow_full_download must be true or false")
        if not _values(self.option(request, "model")):
            raise ConfigurationError("Select at least one climate model")
        if not _values(self.option(request, "variant")):
            raise ConfigurationError("Select at least one ensemble variant")

    def _fetch_catalog(self, url: str, session: requests.Session) -> bytes:
        try:
            response = session.get(url, timeout=(10, 30))
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            reason = f"HTTP {status}" if status is not None else type(exc).__name__
            raise DownloadError(f"Could not read THREDDS catalogue ({reason})") from exc

    def _discover(
        self, request: DownloadRequest
    ) -> tuple[tuple[NexSubsetJob, ...], tuple[str, ...]]:
        _requested_period(request, _values(self.option(request, "scenario")))
        try:
            return self._discover_thredds(request)
        except (DownloadError, ConfigurationError) as exc:
            jobs, warnings = self._discover_aws(request)
            return jobs, (f"THREDDS discovery failed ({exc}); using AWS v2+ metadata, still requesting NCSS spatial subsets.", *warnings)

    def _aws_assets(
        self, model: str, scenario: str, variant: str, variable: str, session: requests.Session,
    ) -> tuple[NexAsset, ...]:
        prefix = "/".join((AWS_PREFIX, model, scenario, variant, variable)) + "/"
        found = []
        token = None
        while True:
            params = {"list-type": "2", "prefix": prefix, "max-keys": 1000}
            if token:
                params["continuation-token"] = token
            try:
                with session.get(AWS_ROOT, params=params, timeout=(10, 30)) as response:
                    response.raise_for_status()
                    root = ElementTree.fromstring(response.content)
            except (requests.RequestException, ElementTree.ParseError) as exc:
                raise DownloadError(f"Could not list AWS NEX assets for {model}/{scenario}/{variant}/{variable}") from exc
            for element in root:
                if element.tag.rsplit("}", 1)[-1] != "Contents":
                    continue
                record = {item.tag.rsplit("}", 1)[-1]: item.text for item in element}
                key = record.get("Key") or ""
                if not key.startswith(prefix) or "/" in key[len(prefix):]:
                    continue
                try:
                    size = int(record.get("Size") or 0)
                except ValueError:
                    continue
                asset = _asset_from_name(
                    key[len(prefix):], "AMES/NEX/GDDP-CMIP6/" + key.removeprefix(AWS_PREFIX + "/"),
                    model=model, scenario=scenario, variant=variant, variable=variable,
                    size=size, etag=(record.get("ETag") or "").strip('"'), backend="aws",
                )
                # Discovery without a THREDDS reference must not downgrade to legacy v1 data.
                if asset is not None and size > 0 and _version_key(asset.version) >= (2, 0):
                    found.append(asset)
            fields = {item.tag.rsplit("}", 1)[-1]: item.text for item in root}
            next_token = fields.get("NextContinuationToken")
            if fields.get("IsTruncated") != "true":
                break
            if not next_token or next_token == token:
                raise DownloadError("AWS NEX listing returned an invalid continuation token")
            token = next_token
        return tuple(found)

    def _discover_aws(self, request: DownloadRequest) -> tuple[tuple[NexSubsetJob, ...], tuple[str, ...]]:
        scenarios = _values(self.option(request, "scenario"))
        _start, _end, periods, temporal_warnings = _requested_period(request, scenarios)
        warnings = list(temporal_warnings)
        jobs = []
        with make_session(retries=1) as session:
            for model in _values(self.option(request, "model")):
                for scenario in scenarios:
                    if periods[scenario] is None:
                        continue
                    start, end = periods[scenario]
                    for variant in _values(self.option(request, "variant")):
                        for variable in request.variables:
                            assets = self._aws_assets(model, scenario, variant, variable, session)
                            selected = subset_jobs(assets, start, end, allow_partial=request.allow_partial)
                            coverage = [(job.start, job.end) for job in selected]
                            for left, right in _omitted_periods(start, end, coverage):
                                warnings.append(
                                    f"Omitting {model}/{scenario}/{variant}/{variable} for "
                                    f"{left}..{right}: no AWS v2+ annual asset."
                                )
                            jobs.extend(selected)
        if not jobs:
            raise DownloadError("No matching NEX v2+ files are available in the AWS archive; legacy versions were not substituted")
        return tuple(jobs), tuple(dict.fromkeys(warnings))

    def _discover_thredds(
        self, request: DownloadRequest
    ) -> tuple[tuple[NexSubsetJob, ...], tuple[str, ...]]:
        models = _values(self.option(request, "model"))
        scenarios = _values(self.option(request, "scenario"))
        variants = _values(self.option(request, "variant"))
        _start, _end, applicable, temporal_warnings = _requested_period(request, scenarios)
        warnings = list(temporal_warnings)
        session = make_session(retries=1)
        try:
            model_refs = _catalog_refs(self._fetch_catalog(self.catalog_root, session), self.catalog_root)
            unknown = [model for model in models if model not in model_refs]
            if unknown:
                raise ConfigurationError(
                    "Model(s) not advertised by NEX THREDDS: " + ", ".join(unknown)
                )
            collections: list[
                tuple[tuple[NexAsset, ...], date, date, str]
            ] = []
            for model in models:
                scenario_refs = _catalog_refs(
                    self._fetch_catalog(model_refs[model], session), model_refs[model]
                )
                for scenario in scenarios:
                    period = applicable[scenario]
                    if period is None:
                        continue
                    local_start, local_end = period
                    if scenario not in scenario_refs:
                        if request.allow_partial:
                            warnings.append(
                                f"Omitting {model}/{scenario} for "
                                f"{local_start.isoformat()}..{local_end.isoformat()}: "
                                "scenario catalog is unavailable."
                            )
                            continue
                        raise DownloadError(f"{model} does not advertise scenario {scenario}")
                    variant_refs = _catalog_refs(
                        self._fetch_catalog(scenario_refs[scenario], session),
                        scenario_refs[scenario],
                    )
                    for variant in variants:
                        if variant not in variant_refs:
                            if request.allow_partial:
                                warnings.append(
                                    f"Omitting {model}/{scenario}/{variant} for "
                                    f"{local_start.isoformat()}..{local_end.isoformat()}: "
                                    "variant catalog is unavailable."
                                )
                                continue
                            raise DownloadError(
                                f"{model}/{scenario} does not advertise variant {variant}"
                            )
                        variable_refs = _catalog_refs(
                            self._fetch_catalog(variant_refs[variant], session),
                            variant_refs[variant],
                        )
                        for variable in request.variables:
                            context = f"{model}/{scenario}/{variant}/{variable}"
                            if variable not in variable_refs:
                                if request.allow_partial:
                                    warnings.append(
                                        f"Omitting {context} for "
                                        f"{local_start.isoformat()}..{local_end.isoformat()}: "
                                        "variable catalog is unavailable."
                                    )
                                    continue
                                raise DownloadError(
                                    f"{model}/{scenario}/{variant} does not advertise {variable}"
                                )
                            xml = self._fetch_catalog(variable_refs[variable], session)
                            assets = parse_asset_catalog(
                                xml,
                                model=model,
                                scenario=scenario,
                                variant=variant,
                                variable=variable,
                            )
                            if not assets and not request.allow_partial:
                                raise DownloadError(
                                    f"No annual files found for {context}"
                                )
                            if not assets:
                                warnings.append(
                                    f"Omitting {context} for "
                                    f"{local_start.isoformat()}..{local_end.isoformat()}: "
                                    "no annual assets are advertised."
                                )
                                continue
                            collections.append((assets, local_start, local_end, context))
        finally:
            session.close()

        jobs: list[NexSubsetJob] = []
        for assets, local_start, local_end, context in collections:
            collection_jobs = subset_jobs(
                assets, local_start, local_end, allow_partial=request.allow_partial
            )
            if request.allow_partial:
                present = {job.asset.year for job in collection_jobs}
                for year in range(local_start.year, local_end.year + 1):
                    if year in present:
                        continue
                    omitted_start = max(local_start, date(year, 1, 1))
                    omitted_end = min(local_end, date(year, 12, 31))
                    warnings.append(
                        f"Omitting {context} for {omitted_start.isoformat()}.."
                        f"{omitted_end.isoformat()}: annual asset is unavailable."
                    )
            jobs.extend(collection_jobs)
        if not jobs:
            raise DownloadError("No requested dates are available in the selected NEX files")
        return tuple(jobs), tuple(dict.fromkeys(warnings))

    def _resolution(
        self, request: DownloadRequest
    ) -> tuple[tuple[NexSubsetJob, ...], tuple[str, ...]]:
        resolved = self._resolved.get(request.fingerprint)
        if resolved is None:
            resolved = self._discover(request)
            self._resolved.clear()
            self._resolved[request.fingerprint] = resolved
        return resolved

    def _jobs(self, request: DownloadRequest) -> tuple[NexSubsetJob, ...]:
        return self._resolution(request)[0]

    def plan(self, request: DownloadRequest) -> DownloadPlan:
        self.validate(request)
        if request.time and "latest" in (request.time.start, request.time.end):
            self._resolved.pop(request.fingerprint, None)
        jobs, warnings = self._resolution(request)
        days = sum((job.end - job.start).days + 1 for job in jobs)
        advertised = sum(job.asset.size or 0 for job in jobs) or None
        return DownloadPlan(
            dataset=self.spec.id,
            period_count=len(jobs),
            slice_count=days,
            estimated_bytes=None,
            details={
                "annual_subsets": len(jobs),
                "daily_slices": days,
                "models": sorted({job.asset.model for job in jobs}),
                "scenarios": sorted({job.asset.scenario for job in jobs}),
                "variants": sorted({job.asset.variant for job in jobs}),
                "grids": sorted({job.asset.grid for job in jobs}),
                "asset_versions": sorted(
                    {job.asset.version for job in jobs if job.asset.version}
                ),
                "assets": [
                    {
                        "model": job.asset.model,
                        "scenario": job.asset.scenario,
                        "variant": job.asset.variant,
                        "variable": job.asset.variable,
                        "year": job.asset.year,
                        "grid": job.asset.grid,
                        "version": job.asset.version,
                        "url_path": job.asset.url_path,
                        "backend": job.asset.backend,
                        "etag": job.asset.etag,
                    }
                    for job in jobs
                ],
                "advertised_full_file_bytes": advertised,
                "allow_full_download": self.option(request, "allow_full_download"),
            },
            warnings=(
                *warnings,
                "Full-global AWS fallback is enabled; complete annual files may be large."
                if self.option(request, "allow_full_download") else
                "Subset-only mode: new full-global AWS downloads are disabled; validated cached sources may be reused.",
            ),
            source_identity="nex:" + hashlib.sha256(json.dumps([
                (job.asset.model, job.asset.scenario, job.asset.variant, job.asset.variable,
                 job.asset.year, job.asset.grid, job.asset.version, Path(job.asset.url_path).name, job.asset.etag)
                for job in jobs
            ], separators=(",", ":")).encode()).hexdigest(),
        )

    def _source_path(self, asset: NexAsset, request: DownloadRequest) -> Path:
        return cache_root(request) / self.spec.id / "sources" / aws_key(asset)

    def _aws_source(
        self, asset: NexAsset, request: DownloadRequest, session: requests.Session,
        progress: ProgressCallback, cancel: CancellationToken,
    ) -> Path:
        cancel.check()
        key = aws_key(asset)
        url = AWS_ROOT + "/" + key
        try:
            with session.head(url, allow_redirects=True, timeout=(10, 30)) as response:
                response.raise_for_status()
                size = int(response.headers.get("Content-Length") or 0)
                etag = response.headers.get("ETag", "").strip('"')
        except (requests.RequestException, ValueError) as exc:
            raise DownloadError(f"AWS cannot provide the selected NEX file/version: {Path(key).name}; no older version was substituted") from exc
        if not size or not etag:
            raise DownloadError("AWS NEX object has no verifiable size/ETag")
        if asset.etag and (asset.etag != etag or asset.size != size):
            raise DownloadError("The planned AWS NEX asset changed; run Plan again")
        path = self._source_path(asset, request)
        metadata_path = path.with_suffix(".nc.json")
        annual = NexSubsetJob(asset, date(asset.year, 1, 1), date(asset.year, 12, 31))
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (metadata["etag"] == etag and metadata["size"] == size
                    and path.stat().st_size == size and checksum(path) == metadata["sha256"]):
                cancel.check()
                validate_nex_source(path, annual, allow_partial=True, full_source=True)
                progress(ProgressEvent("download", f"Reusing cached AWS NEX source {path.name}"))
                return path
        except (OSError, ValueError, KeyError, TypeError, DownloadError):
            pass
        cancel.check()
        if self.option(request, "allow_full_download") is not True:
            raise DownloadError("No valid cached NEX source; full-global downloads are disabled (allow_full_download=false)")
        if available_bytes(path) < size:
            raise DownloadError(f"AWS NEX fallback needs {size / 1024**2:.1f} MiB of free cache space")
        progress(ProgressEvent(
            "warning", f"Caching complete AWS NEX source {path.name} ({size / 1024**2:.1f} MiB); "
            "future requests reuse this file",
        ))
        with atomic_path(path) as temporary:
            stream_download(
                url, temporary, session=session, expected_size=size, headers={"If-Match": f'"{etag}"'},
                timeout=(10, 90), progress=progress, cancel=cancel, resume_path=path,
            )
            cancel.check()
            validate_nex_source(temporary, annual, allow_partial=True, full_source=True)
            if re.fullmatch(r"[a-fA-F0-9]{32}", etag) and checksum(temporary, "md5") != etag.lower():
                raise DownloadError("AWS NEX source failed ETag/MD5 validation")
            cancel.check()
            sha256 = checksum(temporary)
            cancel.check()
        write_json_atomic(metadata_path, {"etag": etag, "size": size, "sha256": sha256, "key": key})
        return path

    @staticmethod
    def _download(
        url: str,
        destination: Path,
        session: requests.Session,
        progress: ProgressCallback,
        cancel: CancellationToken,
    ) -> Path:
        try:
            with session.get(url, stream=True, timeout=(10, 60)) as response:
                if response.status_code >= 400:
                    detail = next(response.iter_content(chunk_size=8192), b"").decode("utf-8", errors="replace").lower()
                    too_large = response.status_code == 413 or any(
                        text in detail for text in ("response too large", "request too big", "request too large")
                    )
                    storage = "storageexceptionnotactive" in detail or "datasettracker" in detail
                    timed_out = response.status_code in {408, 504} or "timed out" in detail
                    reason = "NASA dataset tracking/storage is inactive" if storage else (
                        "request too large" if too_large else "subset service failed"
                    )
                    raise _NcssError(
                        f"NCSS HTTP {response.status_code}: {reason}",
                        retryable=(response.status_code in {406, 408, 415, 429, 500, 502, 503, 504}
                                   or response.status_code == 400 and "format" in detail) and not too_large,
                        can_split=(too_large or timed_out) and not storage,
                    )
                total = (int(response.headers.get("Content-Length") or 0) or None) if (
                    response.headers.get("Content-Encoding", "identity").lower() == "identity"
                ) else None
                with atomic_path(destination, suffix=".part.nc") as temporary:
                    copied = 0
                    with temporary.open("wb") as target:
                        for chunk in response.iter_content(chunk_size=8 * 1024**2):
                            cancel.check()
                            target.write(chunk)
                            copied += len(chunk)
                            progress(ProgressEvent("download", destination.name, bytes_done=copied, bytes_total=total))
                    if total is not None and copied != total:
                        raise _NcssError("NCSS response was truncated", retryable=True)
                    if not _magic_is_netcdf(temporary):
                        raise _NcssError("NCSS returned a non-NetCDF response", retryable=True)
            return destination
        except requests.Timeout as exc:
            raise _NcssError("NCSS subset request timed out", retryable=True, can_split=True) from exc
        except requests.RequestException as exc:
            raise _NcssError(
                f"NCSS connection failed ({type(exc).__name__})", retryable=True,
                can_split="timed out" in str(exc).lower(),
            ) from exc

    def _ncss_subset(
        self, job: NexSubsetJob, request: DownloadRequest, destination: Path,
        session: requests.Session, progress: ProgressCallback, cancel: CancellationToken,
    ) -> tuple[tuple[int, ...], tuple[Any, ...], dict[str, Any]]:
        if restore_checkpoint(destination, validate=_magic_is_netcdf):
            try:
                return validate_nex_source(destination, job, allow_partial=request.allow_partial)
            except DownloadError:
                destination.unlink(missing_ok=True)
        for attempt, accept in enumerate(("netcdf4", "netcdf3", "netcdf4", "netcdf3")):
            cancel.check()
            try:
                self._download(ncss_query_url(job, request, accept=accept), destination, session, progress, cancel)
                result = validate_nex_source(destination, job, allow_partial=request.allow_partial)
                save_checkpoint(destination)
                return result
            except DownloadError as exc:
                if attempt == 3 or isinstance(exc, _NcssError) and not exc.retryable:
                    raise
                progress(ProgressEvent("warning", f"{exc}; retrying the spatial subset ({attempt + 2}/4)."))
                for _ in range(10 * 2**attempt):
                    cancel.check()
                    sleep(0.1)
        raise AssertionError("NCSS retries exhausted")

    def slices(
        self,
        request: DownloadRequest,
        workspace: Path,
        progress: ProgressCallback,
        cancel: CancellationToken,
    ) -> Iterator[RasterSlice]:
        self.validate(request)
        require_commands("gdal_translate")
        jobs, warnings = self._resolution(request)
        self._resolved.pop(request.fingerprint, None)
        for warning in warnings:
            progress(ProgressEvent("warning", warning))
        session = make_session(retries=0)
        session.get_adapter(THREDDS_ROOT).max_retries.raise_on_status = False
        aws_session = make_session(retries=2)
        pending = deque(jobs)
        sources: dict[NexAsset, Path] = {}
        index = 0
        try:
            while pending:
                job = pending.popleft()
                index += 1
                cancel.check()
                stem = "_".join(
                    safe_component(value)
                    for value in (
                        job.asset.variable,
                        job.asset.model,
                        job.asset.scenario,
                        job.asset.variant,
                        job.asset.grid,
                        job.asset.year,
                    )
                )
                subset = workspace / f"{stem}_{job.start}_{job.end}.nc"
                vrt = workspace / f"{stem}.vrt"
                progress(
                    ProgressEvent(
                        "download",
                        f"NEX spatial subset {job.asset.variable} {job.start}..{job.end}",
                        current=index,
                        total=index + len(pending),
                    )
                )
                try:
                    netcdf = sources.get(job.asset, subset)
                    try:
                        if netcdf == subset:
                            bands, times, attrs = self._ncss_subset(job, request, subset, session, progress, cancel)
                        else:
                            bands, times, attrs = validate_nex_source(
                                netcdf, job, allow_partial=request.allow_partial, full_source=True,
                            )
                    except DownloadError as exc:
                        children = _split_job(job) if isinstance(exc, _NcssError) and exc.can_split else ()
                        if children:
                            progress(ProgressEvent("warning", f"{exc}; splitting {job.start}..{job.end} into smaller spatial-subset requests."))
                            pending.extendleft(reversed(children))
                            continue
                        if not self.option(request, "allow_full_download") and not self._source_path(job.asset, request).exists():
                            raise DownloadError(
                                f"{exc}. NCSS spatial subset unavailable for {job.asset.variable} "
                                f"{job.start}..{job.end}; no global file was downloaded. Retry later, "
                                "or explicitly enable allow_full_download for large AWS annual files."
                            ) from exc
                        progress(ProgressEvent("warning", f"{exc}; trying a validated cached source or explicitly enabled AWS fallback."))
                        netcdf = self._aws_source(job.asset, request, aws_session, progress, cancel)
                        bands, times, attrs = validate_nex_source(
                            netcdf, job, allow_partial=request.allow_partial, full_source=True,
                        )
                        sources[job.asset] = netcdf
                    if request.allow_partial:
                        for missing_start, missing_end in _missing_subset_periods(job, times):
                            progress(ProgressEvent(
                                "warning", f"Omitting {job.asset.model}/{job.asset.scenario}/"
                                f"{job.asset.variant}/{job.asset.variable} for "
                                f"{missing_start}..{missing_end}: NEX source has no slice.",
                            ))
                    # A small VRT clips the source without loading global arrays.
                    source = f'NETCDF:"{netcdf}":{job.asset.variable}'
                    stride = int(self.option(request, "horizontal_stride"))
                    if stride > 1:
                        require_commands("gdalwarp")
                        resolution = f"{0.25 * stride:g}"
                        command = (
                            "gdalwarp", "-q", "-of", "VRT", "-s_srs", "EPSG:4326", "-t_srs", "EPSG:4326",
                            "-te", f"{request.bbox.west:g}", f"{request.bbox.south:g}",
                            f"{request.bbox.east:g}", f"{request.bbox.north:g}",
                            "-tr", resolution, resolution, "-tap", "-r", "near", source, vrt,
                        )
                    else:
                        command = (
                            "gdal_translate", "-q", "-of", "VRT", "-a_srs", "EPSG:4326", "-projwin",
                            f"{request.bbox.west:g}", f"{request.bbox.north:g}",
                            f"{request.bbox.east:g}", f"{request.bbox.south:g}", source, vrt,
                        )
                    run(command, cancel=cancel)
                    for band, timestamp in zip(bands, times):
                        cancel.check()
                        yield RasterSlice(
                            variable=job.asset.variable,
                            source=vrt,
                            time=timestamp,
                            band=band,
                            dimensions={
                                "model": job.asset.model,
                                "scenario": job.asset.scenario,
                                "variant": job.asset.variant,
                                "grid": job.asset.grid,
                            },
                            attrs={
                                **attrs,
                                "source": "NASA NEX-GDDP-CMIP6",
                                "source_model": job.asset.model,
                                "experiment": job.asset.scenario,
                                "variant_label": job.asset.variant,
                            },
                        )
                finally:
                    vrt.unlink(missing_ok=True)
                    subset.unlink(missing_ok=True)
        finally:
            session.close()
            aws_session.close()
