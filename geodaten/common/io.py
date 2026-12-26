"""Streaming HTTP and atomic filesystem helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator, Mapping
from urllib.parse import urlsplit, urlunsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from geodaten.common.errors import DownloadError
from geodaten.common.models import DownloadRequest
from geodaten.common.progress import CancellationToken, ProgressCallback, ProgressEvent, null_progress


def cache_root(request: DownloadRequest) -> Path:
    """Return the staging root shared by the service and source-caching providers.

    A provider that reuses one large monolithic source across requests writes it
    below this directory so that only request scratch data is discarded.
    """

    return request.cache_dir or (request.output_dir / ".geodaten-cache")


def safe_component(value: Any, *, fallback: str = "value") -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9._-]+", "-", text).strip("-._")
    return text or fallback


def redacted_url(value: str) -> str:
    """Remove credentials and query/fragment tokens from a URL."""

    try:
        parsed = urlsplit(str(value))
        if parsed.scheme.lower() not in {"http", "https", "s3"} or not parsed.hostname:
            return str(value)
        hostname = parsed.hostname
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        netloc = hostname + (f":{parsed.port}" if parsed.port else "")
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except (TypeError, ValueError):
        return "<redacted-url>"


def make_session(retries: int = 5, backoff: float = 1.0) -> requests.Session:
    retry = Retry(
        total=max(0, retries),
        connect=max(0, retries),
        read=max(0, retries),
        status=max(0, retries),
        backoff_factor=max(0.0, backoff),
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.headers["User-Agent"] = "geodaten/0.1"
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def remote_exists(session: Any, url: str, label: str) -> bool:
    """Check one public HTTP asset without downloading its body."""

    response: Any = None
    try:
        response = session.head(url, allow_redirects=True, timeout=(30, 90))
        if response.status_code in {405, 501}:
            response.close()
            response = session.get(
                url,
                headers={"Range": "bytes=0-0"},
                stream=True,
                allow_redirects=True,
                timeout=(30, 90),
            )
        with response:
            if response.status_code == 404:
                return False
            response.raise_for_status()
            return True
    except requests.RequestException as exc:
        raise DownloadError(f"Could not check availability of {label}") from exc


@contextmanager
def atomic_path(final: Path, *, suffix: str = ".part") -> Iterator[Path]:
    final = Path(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = final.with_name(f".{final.name}.{uuid.uuid4().hex}{suffix}")
    try:
        yield temporary
        os.replace(temporary, final)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def stream_download(
    url: str,
    destination: Path,
    *,
    session: requests.Session | None = None,
    headers: Mapping[str, str] | None = None,
    expected_size: int | None = None,
    timeout: tuple[float, float] = (30.0, 300.0),
    chunk_size: int = 8 * 1024 * 1024,
    progress: ProgressCallback = null_progress,
    cancel: CancellationToken | None = None,
    method: str = "GET",
    resume_path: Path | None = None,
    revision: str | None = None,
    response_revision: Callable[[requests.Response], str | None] | None = None,
) -> Path:
    """Stream atomically; retain a verifiable byte prefix during a download run."""
    from geodaten.common.resume import checkpoint_path

    own_session = session is None
    active = session or make_session()
    send = active.get if method == "GET" else partial(active.post, allow_redirects=False)
    part = checkpoint_path(
        resume_path or destination, key=f"{redacted_url(url)}\0{revision or ''}", transfer=True,
    )
    arguments = dict(headers or {})
    if part is not None:
        arguments["Accept-Encoding"] = "identity"
    try:
        if part is None:
            with send(url, headers=arguments, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                if response.status_code != 200:
                    raise DownloadError(f"Unexpected HTTP {response.status_code} from download endpoint")
                _check_revision(response, revision, response_revision)
                total = expected_size if expected_size is not None else _body_length(response)
                with atomic_path(destination) as temporary:
                    _copy_http(response, temporary, 0, total, destination.name, chunk_size, progress, cancel)
        else:
            _resume_http(
                send, url, arguments, timeout, destination, part, expected_size,
                revision, response_revision, chunk_size, progress, cancel,
            )
        return destination
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        detail = f"HTTP {status}" if status is not None else type(exc).__name__
        # Prepared requests can contain authentication headers and URLs.
        raise DownloadError(f"Could not download {redacted_url(url)} ({detail})") from None
    finally:
        if own_session:
            active.close()


def _body_length(response: requests.Response) -> int | None:
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        return None
    raw = response.headers.get("Content-Length", "")
    return int(raw) if raw.isdecimal() else None


def _check_revision(response, revision, response_revision) -> None:
    if revision is not None and (response_revision is None or response_revision(response) != revision):
        raise DownloadError("Remote file revision changed; run the request again.")


def _copy_http(response, path, offset, total, name, chunk_size, progress, cancel) -> None:
    copied = offset
    with path.open("ab" if offset else "wb") as target:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if cancel:
                cancel.check()
            if not chunk:
                continue
            if total is not None and copied + len(chunk) > total:
                raise DownloadError(f"Size mismatch for {name}: response exceeds expected size")
            target.write(chunk)
            copied += len(chunk)
            progress(ProgressEvent("download", name, bytes_done=copied, bytes_total=total))
        if cancel:
            cancel.check()
    if total is not None and copied != total:
        raise DownloadError(f"Size mismatch for {name}: expected {total}, received {copied}")


def _resume_http(
    send, url, headers, timeout, destination, part, expected_size,
    revision, response_revision, chunk_size, progress, cancel,
) -> None:
    metadata = part.with_suffix(part.suffix + ".json")
    offset, previous_tag, previous_total = 0, "", None
    try:
        state = json.loads(metadata.read_text(encoding="utf-8"))
        size = part.stat().st_size
        total = state["total"]
        tag = state["etag"]
        if isinstance(total, int) and isinstance(tag, str) and 0 < size < total and (
            revision is not None or re.fullmatch(r'"[^"\r\n]*"', tag)
        ) and (expected_size is None or total == expected_size):
            offset, previous_tag, previous_total = size, tag, total
    except (OSError, ValueError, KeyError, TypeError):
        pass

    for _ in range(2):
        if cancel:
            cancel.check()
        request_headers = dict(headers)
        if offset:
            request_headers["Range"] = f"bytes={offset}-"
            if previous_tag:
                request_headers["If-Range"] = previous_tag
        with send(url, headers=request_headers, stream=True, timeout=timeout) as response:
            status = response.status_code
            if status == 416 and offset:
                offset = 0
                continue
            response.raise_for_status()
            if status not in {200, 206}:
                raise DownloadError(f"Unexpected HTTP {status} from download endpoint")
            _check_revision(response, revision, response_revision)
            raw_tag = response.headers.get("ETag", "")
            tag = raw_tag if re.fullmatch(r'"[^"\r\n]*"', raw_tag) else ""
            identity = response.headers.get("Content-Encoding", "identity").lower() == "identity"
            if status == 206:
                if not offset:
                    raise DownloadError("Unexpected partial response to a full-file download")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if not identity or not match or tuple(map(int, match.groups())) != (
                    offset, previous_total - 1, previous_total,
                ) or (revision is None and tag != previous_tag):
                    offset = 0
                    continue
                total = previous_total
                progress(ProgressEvent("download", f"Resuming {destination.name} at byte {offset}"))
            else:
                offset = 0
                total = expected_size if expected_size is not None else _body_length(response)
                # Do not let a crash associate old bytes with a new validator.
                part.unlink(missing_ok=True)
            if not identity or not total or (not tag and revision is None):
                metadata.unlink(missing_ok=True)
                with atomic_path(destination) as temporary:
                    _copy_http(response, temporary, 0, total, destination.name, chunk_size, progress, cancel)
                return
            write_json_atomic(metadata, {"total": total, "etag": tag})
            _copy_http(response, part, offset, total, destination.name, chunk_size, progress, cancel)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(part, destination)
            metadata.unlink(missing_ok=True)
            return
    raise DownloadError(f"Could not resume {destination.name} safely")


def copy_stream(
    source: BinaryIO,
    destination: BinaryIO,
    *,
    chunk_size: int = 8 * 1024 * 1024,
    cancel: CancellationToken | None = None,
) -> int:
    copied = 0
    while True:
        if cancel:
            cancel.check()
        chunk = source.read(chunk_size)
        if not chunk:
            return copied
        destination.write(chunk)
        copied += len(chunk)


def checksum(path: Path, algorithm: str = "sha256", chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def available_bytes(path: Path) -> int:
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
