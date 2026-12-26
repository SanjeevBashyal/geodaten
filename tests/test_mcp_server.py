from __future__ import annotations

import pytest

from geodaten import cli, mcp_server, slurm


def test_datasets_lists_providers() -> None:
    assert "chirps" in mcp_server.datasets()


def test_plan_forwards_request_to_cli(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(cli, "main", lambda argv: seen.append(argv) or print("{}") or 0)
    assert mcp_server.plan(
        "chirps", [0, 0, 1, 1], start="2000", end="2001", variables=["precip"],
        options={"k": "v"}, split=["year"], output="o",
    ).strip() == "{}"
    assert seen == [[
        "plan", "chirps", "--bbox", "0", "0", "1", "1", "--output", "o",
        "--start", "2000", "--end", "2001", "-v", "precip", "-O", "k=v", "--split", "year",
    ]]


def test_submit_creates_array_job(monkeypatch, tmp_path) -> None:
    scripts = []
    monkeypatch.setattr(slurm, "submit", lambda text, log_dir: scripts.append(text) or "42")
    out = mcp_server.submit(
        "chirps", [0, 0, 1, 1], start="2000", end="2002", split=["year"],
        output=str(tmp_path), sbatch=["--partition=transfer"], max_parallel=2,
    )
    assert "Submitted Slurm job 42 (3 tasks)" in out
    assert "#SBATCH --array=0-2%2" in scripts[0] and "#SBATCH --partition=transfer" in scripts[0]


def test_errors_are_raised_not_exited() -> None:
    with pytest.raises(RuntimeError, match="invalid choice"):
        mcp_server.info("no_such_dataset")


class FakeProc:
    pid = 4321

    def __init__(self, argv, stdout, **kw) -> None:
        self.argv, self.codes, self.signals = argv, [None, 0], []
        stdout.write("[complete] Completed 1 output file(s)\n")

    def poll(self):
        return self.codes.pop(0) if len(self.codes) > 1 else self.codes[0]

    def send_signal(self, sig) -> None:
        self.signals.append(sig)


def test_local_download_status_and_cancel(monkeypatch, tmp_path) -> None:
    procs = []
    monkeypatch.setattr(
        mcp_server.subprocess, "Popen", lambda *a, **kw: procs.append(FakeProc(*a, **kw)) or procs[-1]
    )
    out = mcp_server.download("chirps", [0, 0, 1, 1], start="2000", end="2000", output=str(tmp_path))
    assert out.startswith("Started local-4321; log: " + str(tmp_path / "local-logs"))
    assert procs[0].argv[1:] == [
        "-m", "geodaten", "download", "chirps", "--bbox", "0", "0", "1", "1",
        "--output", str(tmp_path), "--start", "2000", "--end", "2000",
    ]
    assert mcp_server.cancel("local-4321") == "Sent interrupt to local-4321"
    assert procs[0].signals == [mcp_server.signal.SIGINT]
    status = mcp_server.job_status("local-4321")
    assert status.startswith("COMPLETED\nlog: ") and "[complete] Completed 1" in status
    assert mcp_server.cancel("local-4321") == "local-4321 already finished"
    with pytest.raises(ValueError, match="Unknown local job"):
        mcp_server.job_status("local-1")
