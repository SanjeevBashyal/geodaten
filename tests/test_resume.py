from dataclasses import replace

import pytest
import requests

from geodaten.common.errors import DownloadError
from geodaten.common.io import stream_download
from geodaten.common.models import BBox, DownloadRequest, OutputFormat, TimeRange
from geodaten.common.resume import restore_checkpoint, resume_scope, save_checkpoint


class Response:
    def __init__(self, status, data, headers=None, *, interrupt=False):
        self.status_code, self.data, self.headers = status, data, headers or {}
        self.interrupt = interrupt

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def iter_content(self, chunk_size):
        yield self.data
        if self.interrupt:
            raise requests.ConnectionError("interrupted")


class Session:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.headers = []

    def get(self, _url, *, headers, **_kwargs):
        self.headers.append(headers)
        return next(self.responses)


@pytest.fixture
def request_and_attempts(tmp_path):
    item = DownloadRequest("fake", BBox(10, 20, 12, 22), ("pr",), OutputFormat.NETCDF, tmp_path)
    attempts = [tmp_path / "cache" / name for name in ("work-a", "work-b")]
    for path in attempts:
        path.mkdir(parents=True)
    return item, attempts


@pytest.mark.parametrize("reply", ["range", "ignored", "wrong_offset", "changed_tag", "unsatisfiable", "no_etag"])
def test_http_resume_never_splices_unverified_payloads(request_and_attempts, reply):
    item, (first, retry) = request_and_attempts
    header = {"Content-Length": "6"}
    if reply != "no_etag":
        header["ETag"] = '"old"'
    full = Response(200, b"abcdef", {"Content-Length": "6", "ETag": '"new"'})
    responses = [Response(200, b"abc", header, interrupt=True)]
    if reply == "range":
        responses.append(Response(206, b"def", {"Content-Range": "bytes 3-5/6", "ETag": '"old"'}))
    elif reply in {"wrong_offset", "changed_tag", "unsatisfiable"}:
        responses.append(Response(
            416 if reply == "unsatisfiable" else 206,
            b"wrong",
            {"Content-Range": "bytes 2-5/6" if reply == "wrong_offset" else "bytes 3-5/6",
             "ETag": '"new"' if reply == "changed_tag" else '"old"'},
        ))
        responses.append(full)
    else:
        responses.append(full)
    session = Session(responses)
    with pytest.raises(DownloadError, match="ConnectionError"), resume_scope(item, "v1", first):
        stream_download("https://example.test/a?token=redacted", first / "a", session=session)
    assert not (first / "a").exists()
    with resume_scope(item, "v1", retry):
        stream_download("https://example.test/a?token=refreshed", retry / "a", session=session)
    if reply == "no_etag":
        assert "Range" not in session.headers[1]
    else:
        assert session.headers[1]["Range"] == "bytes=3-"
        assert session.headers[1]["If-Range"] == '"old"'
    if len(session.headers) == 3:
        assert "Range" not in session.headers[2]
    assert (retry / "a").read_bytes() == b"abcdef"
    assert not list((first.parent / ".resume").rglob("*.json"))


def test_post_resume_uses_published_revision_without_etag(request_and_attempts):
    item, (first, retry) = request_and_attempts
    session = Session([
        Response(200, b"abc", {"Rev": "v1"}, interrupt=True),
        Response(206, b"def", {"Rev": "v1", "Content-Range": "bytes 3-5/6"}),
    ])
    session.post = session.get
    args = dict(method="POST", expected_size=6, revision="v1", response_revision=lambda response: response.headers["Rev"], session=session)
    with pytest.raises(DownloadError), resume_scope(item, "v1", first):
        stream_download("https://example.test/content", first / "a", **args)
    with resume_scope(item, "v1", retry):
        stream_download("https://example.test/content", retry / "a", **args)
    assert session.headers[1]["Range"] == "bytes=3-"
    assert "If-Range" not in session.headers[1]
    assert (retry / "a").read_bytes() == b"abcdef"


def test_checkpoints_are_isolated_by_source_version_and_cleaned_on_success(request_and_attempts):
    item, (first, retry) = request_and_attempts
    with pytest.raises(RuntimeError), resume_scope(item, "v1", first):
        (first / "block").write_bytes(b"finished")
        save_checkpoint(first / "block", key="var:time")
        raise RuntimeError("interrupted")
    for changed, version in (
        (item, "v2"),
        (replace(item, overwrite=True), "v1"),
        (replace(item, time=TimeRange("2020", "latest")), ""),
    ):
        with resume_scope(changed, version, retry):
            assert not restore_checkpoint(retry / "block", key="var:time")
    with resume_scope(item, "v1", retry):
        assert not restore_checkpoint(retry / "block", key="wrong")
        assert restore_checkpoint(retry / "block", key="var:time")
        assert (retry / "block").read_bytes() == b"finished"
    with resume_scope(item, "v1", retry):
        assert not restore_checkpoint(retry / "another", key="var:time")
    assert not [path for path in (retry.parent / ".resume").iterdir() if path.is_dir()]


def test_same_request_cannot_write_into_an_active_resume_cache(request_and_attempts):
    item, (first, retry) = request_and_attempts
    with resume_scope(item, "v1", first):
        with pytest.raises(DownloadError, match="already downloading"):
            with resume_scope(item, "v1", retry):
                pytest.fail("another writer entered the active cache")


def test_cached_body_cannot_be_used_if_published_revision_changed(request_and_attempts):
    item, (first, retry) = request_and_attempts
    session = Session([
        Response(200, b"abc", {"Rev": "v1"}, interrupt=True),
        Response(206, b"xyz", {"Rev": "v2", "Content-Range": "bytes 3-5/6"}),
    ])
    args = dict(expected_size=6, revision="v1", response_revision=lambda response: response.headers["Rev"], session=session)
    with pytest.raises(DownloadError), resume_scope(item, "v1", first):
        stream_download("https://example.test/a", first / "a", **args)
    with pytest.raises(DownloadError, match="revision changed"), resume_scope(item, "v1", retry):
        stream_download("https://example.test/a", retry / "a", **args)
    assert not (retry / "a").exists()
