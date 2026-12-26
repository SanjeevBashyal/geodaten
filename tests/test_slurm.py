from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from geodaten import cli, slurm
from geodaten.common.errors import ConfigurationError
from geodaten.common.models import BBox, DownloadRequest, TimeRange

ARGS = ["--bbox", "0", "0", "1", "1", "--start", "2000", "--end", "2002"]


def _request(start="2000", end="2002", variables=("a", "b"), time=True) -> DownloadRequest:
    return DownloadRequest(
        dataset="x",
        bbox=BBox.from_values([0, 0, 1, 1]),
        variables=variables,
        output_format="tif",
        output_dir=Path("out"),
        time=TimeRange(start, end) if time else None,
    )


def _times(requests):
    return [(item.time.start, item.time.end) for item in requests]


def test_split_by_variable_and_year() -> None:
    parts = slurm.split(_request(), ["variable", "year"])
    assert [(item.variables, item.time.start) for item in parts] == [
        (("a",), "2000"), (("a",), "2001"), (("a",), "2002"),
        (("b",), "2000"), (("b",), "2001"), (("b",), "2002"),
    ]
    assert slurm.split(_request(), []) == [_request()]


def test_split_year_keeps_bounds_and_granularity() -> None:
    assert _times(slurm.split(_request("2000-03-15", "2002-02-01"), ["year"])) == [
        ("2000-03-15", "2000-12-31"), ("2001-01-01", "2001-12-31"), ("2002-01-01", "2002-02-01"),
    ]
    assert _times(slurm.split(_request("2000-01", "2001-06"), ["year"])) == [
        ("2000-01", "2000-12"), ("2001-01", "2001-06"),
    ]


@pytest.mark.parametrize(
    "request_", [_request("earliest", "2002"), _request("2003", "2002"), _request(time=False)]
)
def test_split_year_rejects_open_reversed_or_static(request_) -> None:
    with pytest.raises(ConfigurationError):
        slurm.split(request_, ["year"])


def test_script_has_array_throttle_env_and_extra_options() -> None:
    text = slurm.script(["download", "x", *ARGS], 6, 3, ["--partition=transfer"], Path("/logs"), "x")
    for line in (
        "#SBATCH --array=0-5%3",
        "#SBATCH --export=ALL",
        "#SBATCH --output=/logs/%x_%A_%a.log",
        "#SBATCH --partition=transfer",
    ):
        assert line in text.splitlines()
    assert text.rstrip().endswith("download x " + " ".join(ARGS) + " --task-id $SLURM_ARRAY_TASK_ID")


def test_submit_pipes_script_to_sbatch_and_creates_log_dir(monkeypatch, tmp_path) -> None:
    calls = []
    monkeypatch.setattr(
        slurm.subprocess, "run",
        lambda cmd, **kw: calls.append((cmd, kw)) or SimpleNamespace(returncode=0, stdout="123;eve\n"),
    )
    assert slurm.submit("#!/bin/bash\n", tmp_path / "logs") == "123"
    assert calls[0][0] == ["sbatch", "--parsable"] and calls[0][1]["input"] == "#!/bin/bash\n"
    assert (tmp_path / "logs").is_dir()


def test_status_rejects_non_job_ids() -> None:
    with pytest.raises(ValueError):
        slurm.status("1; rm -rf /")


def test_cli_task_id_downloads_only_that_part(monkeypatch, tmp_path) -> None:
    seen = []
    monkeypatch.setattr(
        cli.DownloadService, "download",
        lambda self, request, **kw: seen.append(request) or SimpleNamespace(outputs=(), manifest="m"),
    )
    argv = ["download", "chirps", *ARGS, "--output", str(tmp_path), "--split", "year", "--task-id", "1"]
    assert cli.main(argv) == 0
    assert _times(seen) == [("2001", "2001")]
    assert cli.main([*argv[:-1], "3"]) == 2


def test_cli_slurm_print_has_no_credentials(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.setenv("CDSAPI_KEY", "very-secret-key")
    argv = ["download", "era5_land", *ARGS, "--output", str(tmp_path), "--split", "year", "--slurm", "print"]
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert "#SBATCH --array=0-2%4" in text and "very-secret-key" not in text
    assert cli.main([*argv, "--prompt-credentials"]) == 2


def test_cancel_runs_scancel_and_rejects_bad_ids(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        slurm.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=0)
    )
    assert slurm.cancel("123_4") == "Cancelled Slurm job 123_4"
    assert calls == [["scancel", "123_4"]]
    with pytest.raises(ValueError):
        slurm.cancel("123 456")
