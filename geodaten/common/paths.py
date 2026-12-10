"""Readable request directories with private, persistent resume identities."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from itertools import count
from pathlib import Path

from geodaten.common.errors import OutputError
from geodaten.common.io import safe_component, write_json_atomic
from geodaten.common.models import DownloadRequest


def _uses_latest(request: DownloadRequest) -> bool:
    return request.time is not None and any(
        str(value).strip().lower() == "latest"
        for value in (request.time.start, request.time.end)
    )


def _prefix(request: DownloadRequest) -> str:
    west, south, east, north = (
        str(value).removesuffix(".0") if value else "0"
        for value in request.bbox.as_tuple()
    )
    period = (
        f"{safe_component(request.time.start)}_to_{safe_component(request.time.end)}"
        if request.time else "static"
    )
    return f"lon_{west}_to_{east}__lat_{south}_to_{north}__data_{period}__requested_"


def output_root(request: DownloadRequest, source_identity: str = "") -> Path:
    """Reserve one timestamped directory, or find this exact request's directory.

    The marker exists before any data is written, so interrupted runs can resume
    without depending on a completed manifest or retaining a process-wide cache.
    """

    source = "" if _uses_latest(request) else source_identity
    identity = hashlib.sha256(f"{request.fingerprint}\0{source}".encode()).hexdigest()
    parent = request.output_dir / safe_component(request.dataset)
    if parent.is_symlink():
        raise OutputError("The dataset output directory must not be a symbolic link")
    prefix = _prefix(request)
    for candidate in sorted(parent.glob(prefix + "*"), reverse=True):
        marker = candidate / ".request.json"
        try:
            if candidate.is_symlink() or not candidate.is_dir() or marker.is_symlink() or not marker.is_file():
                continue
            if marker.stat().st_size > 4096:
                continue
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved.get("schema") == 1 and saved.get("output_fingerprint") == identity:
                return candidate
        except (OSError, ValueError, AttributeError):
            continue

    requested = datetime.now(UTC)
    stamp = requested.strftime("%Y%m%dT%H%M%SZ")
    parent.mkdir(parents=True, exist_ok=True)
    for number in count(1):
        suffix = "" if number == 1 else f"_{number}"
        root = parent / (prefix + stamp + suffix)
        try:
            root.mkdir()
        except FileExistsError:
            continue
        write_json_atomic(root / ".request.json", {
            "schema": 1,
            "request_fingerprint": request.fingerprint,
            "output_fingerprint": identity,
            "requested_utc": requested.isoformat(timespec="seconds"),
        })
        return root
    raise AssertionError("Could not allocate an output directory")
