from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from geodaten.common import paths
from geodaten.common.errors import OutputError
from geodaten.common.models import BBox, DownloadRequest, OutputFormat, TimeRange
from geodaten.common.writers import NetCDFWriter, ShapefileWriter, TiffWriter


@pytest.fixture
def clock(monkeypatch):
    class Clock(datetime):
        value = datetime(2026, 12, 10, 17, tzinfo=UTC)

        @classmethod
        def now(cls, tz=None):
            return cls.value.astimezone(tz)

    monkeypatch.setattr(paths, "datetime", Clock)
    return Clock


def request(tmp_path):
    return DownloadRequest(
        "nex_gddp_cmip6", BBox(85, 26, 87, 28), ("pr",), OutputFormat.NETCDF,
        tmp_path, TimeRange("2015-01-01", "2016-12-31"),
        credentials={"token": "never-include-this"},
    )


def test_readable_request_directory_and_private_identity(tmp_path, clock):
    item = request(tmp_path)
    root = paths.output_root(item, "source-version")
    assert root == tmp_path / "nex_gddp_cmip6" / (
        "lon_85_to_87__lat_26_to_28__data_2015-01-01_to_2016-12-31"
        "__requested_20261210T170000Z"
    )
    marker = (root / ".request.json").read_text()
    metadata = json.loads(marker)
    assert metadata["requested_utc"] == "2026-12-10T17:00:00+00:00"
    assert metadata["request_fingerprint"] == item.fingerprint
    assert "never-include-this" not in str(root) + marker
    assert "source-version" not in marker


def test_matching_retry_keeps_first_timestamp_and_ignores_execution_settings(tmp_path, clock):
    item = request(tmp_path)
    root = paths.output_root(item, "v1")
    marker = (root / ".request.json").read_bytes()
    clock.value += timedelta(days=1)
    retry = replace(item, credentials={"token": "another-token"}, overwrite=True,
                    workers=8, cache_dir=tmp_path / "another-cache")
    assert paths.output_root(retry, "v1") == root
    assert (root / ".request.json").read_bytes() == marker
    assert len(list(root.parent.iterdir())) == 1


@pytest.mark.parametrize("change", [
    {"variables": ("tas",)}, {"output_format": OutputFormat.TIF},
    {"options": {"scenario": "ssp585"}}, {"allow_partial": True},
])
def test_different_requests_get_distinct_folders_even_in_same_second(tmp_path, clock, change):
    item = request(tmp_path)
    first = paths.output_root(item)
    other = replace(item, **change)
    second = paths.output_root(other)
    assert first != second and second.name == first.name + "_2"
    assert paths.output_root(item) == first
    assert paths.output_root(other) == second


def test_source_versions_separate_explicit_requests_but_latest_keeps_one_root(tmp_path, clock):
    item = request(tmp_path)
    first = paths.output_root(item, "v1")
    second = paths.output_root(item, "v2")
    assert first != second
    assert paths.output_root(item, "v1") == first
    latest = replace(item, time=TimeRange("earliest", "latest"))
    refreshable = paths.output_root(latest, "v1")
    clock.value += timedelta(days=1)
    assert paths.output_root(latest, "v2") == refreshable
    assert "__data_earliest_to_latest__" in refreshable.name


@pytest.mark.parametrize("bbox, expected", [
    (BBox(-87.12345678901234, -28.12345678901234, -85.125, -26.125),
     "lon_-87.12345678901234_to_-85.125__lat_-28.12345678901234_to_-26.125"),
    (BBox(170, -10, -170, 10), "lon_170_to_-170__lat_-10_to_10"),
    (BBox(-0.0, -0.0, 1, 1), "lon_0_to_1__lat_0_to_1"),
])
def test_coordinate_precision_signs_and_antimeridian_are_preserved(tmp_path, clock, bbox, expected):
    root = paths.output_root(replace(request(tmp_path), bbox=bbox))
    assert root.name.startswith(expected + "__")


def test_static_and_subdaily_requests_have_portable_labels(tmp_path, clock):
    item = request(tmp_path)
    static = paths.output_root(replace(item, time=None))
    assert "__data_static__requested_" in static.name
    hourly = paths.output_root(replace(item, time=TimeRange("2020-01-01T12:30:00+00:00", "2020-01-01T13:30:00+00:00")))
    assert re.fullmatch(r"[A-Za-z0-9._-]+", hourly.name)
    assert "12-30-00" in hourly.name and "13-30-00" in hourly.name


@pytest.mark.parametrize("damage", ["missing", "invalid", "list", "oversized", "mismatch"])
def test_untrusted_or_unidentified_folders_are_preserved_not_reused(tmp_path, clock, damage):
    item = request(tmp_path)
    root = paths.output_root(item)
    marker = root / ".request.json"
    if damage == "missing":
        marker.unlink()
    elif damage == "invalid":
        marker.write_text("{invalid")
    elif damage == "list":
        marker.write_text("[]")
    elif damage == "oversized":
        marker.write_text(" " * 4097)
    else:
        marker.write_text(json.dumps({"schema": 1, "output_fingerprint": "another-request"}))
    user_file = root / "keep.txt"
    user_file.write_text("do not modify")
    second = paths.output_root(item)
    assert second != root
    assert user_file.read_text() == "do not modify"


@pytest.mark.parametrize("target", ["directory", "marker"])
def test_symlinked_candidates_are_not_reused(tmp_path, clock, target):
    item = request(tmp_path)
    root = paths.output_root(item)
    marker = root / ".request.json"
    original = marker.read_bytes()
    if target == "directory":
        elsewhere = tmp_path / "elsewhere"
        root.rename(elsewhere)
        root.symlink_to(elsewhere, target_is_directory=True)
    else:
        elsewhere = tmp_path / "elsewhere.json"
        marker.rename(elsewhere)
        marker.symlink_to(elsewhere)
    assert paths.output_root(item) != root
    assert (elsewhere / ".request.json" if target == "directory" else elsewhere).read_bytes() == original


def test_dataset_symlink_is_rejected(tmp_path, clock):
    item = request(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / item.dataset).symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(OutputError, match="symbolic link"):
        paths.output_root(item)
    assert not list(elsewhere.iterdir())


def test_legacy_hash_folders_are_not_migrated_or_modified(tmp_path, clock):
    item = request(tmp_path)
    legacy = tmp_path / item.dataset / item.fingerprint
    legacy.mkdir(parents=True)
    old = legacy / "old.nc"
    old.write_bytes(b"existing dataset")
    root = paths.output_root(item)
    assert root != legacy
    assert old.read_bytes() == b"existing dataset"
    assert set(legacy.iterdir()) == {old}


@pytest.mark.parametrize("writer, output_format", [
    (TiffWriter, OutputFormat.TIF), (NetCDFWriter, OutputFormat.NETCDF), (ShapefileWriter, OutputFormat.SHP),
])
def test_all_writers_reserve_and_reuse_readable_roots(tmp_path, clock, writer, output_format):
    item = replace(request(tmp_path), output_format=output_format)
    first = writer(item, source_identity="v1")
    clock.value += timedelta(days=1)
    second = writer(item, source_identity="v1")
    assert first.root == second.root and "__requested_20261210T170000Z" in first.root.name
    first.abort()
    second.abort()
