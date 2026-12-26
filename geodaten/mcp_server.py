"""MCP server that lets AI agents list, plan, and run geodaten downloads.

Run ``geodaten-mcp`` (stdio). Every tool goes through the CLI, so validation is
the same. Downloads run as a local background process or as Slurm jobs, never
inside this process, so long requests cannot time out a tool call.
"""

from __future__ import annotations

import contextlib
import io
import signal
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from geodaten import cli, slurm

Split = Literal["variable", "year"]
# Local downloads started by this server: id -> (process, log file).
_LOCAL: dict[str, tuple[subprocess.Popen, Path]] = {}


def _run(argv: list[str]) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = cli.main(argv)
        except SystemExit as exc:  # argparse errors must not stop the server
            code = exc.code
    if code:
        raise RuntimeError(out.getvalue().strip() or f"geodaten exited with {code}")
    return out.getvalue()


def _request(dataset, bbox, start, end, variables, format, options, split, output) -> list[str]:
    argv = [dataset, "--bbox", *map(str, bbox), "--output", output]
    for flag, value in (("--start", start), ("--end", end), ("--format", format)):
        if value:
            argv += [flag, value]
    for name in variables or ():
        argv += ["-v", name]
    for key, value in (options or {}).items():
        argv += ["-O", f"{key}={value}"]
    for axis in split or ():
        argv += ["--split", axis]
    return argv


def datasets() -> str:
    """List dataset ids, their access type (public or user credentials), and titles."""
    return _run(["datasets"])


def info(dataset: str) -> str:
    """Show a dataset's variables, formats, options, temporal coverage, and credential fields as JSON."""
    return _run(["info", dataset])


def plan(
    dataset: str,
    bbox: list[float],
    start: str | None = None,
    end: str | None = None,
    variables: list[str] | None = None,
    format: str | None = None,
    options: dict[str, str] | None = None,
    split: list[Split] | None = None,
    output: str = "geodaten-output",
) -> str:
    """Validate a request and summarise it as JSON without downloading.

    bbox is [west, south, east, north] in WGS84. With split, "tasks" gives the
    number of Slurm array tasks that submit would create.
    """
    return _run(["plan", *_request(dataset, bbox, start, end, variables, format, options, split, output)])


def submit(
    dataset: str,
    bbox: list[float],
    start: str | None = None,
    end: str | None = None,
    variables: list[str] | None = None,
    format: str | None = None,
    options: dict[str, str] | None = None,
    split: list[Split] | None = None,
    output: str = "geodaten-output",
    sbatch: list[str] | None = None,
    max_parallel: int = 4,
) -> str:
    """Submit the request as a Slurm array job, one task per split part, and return the job id.

    sbatch holds extra options such as "--partition=transfer" or "--time=1-00:00:00".
    Credentials come from this server's environment; finished parts are reused on resubmit.
    """
    argv = ["download", *_request(dataset, bbox, start, end, variables, format, options, split, output)]
    argv += ["--slurm", "submit", "--max-parallel", str(max_parallel)]
    argv += [f"--sbatch={arg}" for arg in sbatch or ()]
    return _run(argv)


def download(
    dataset: str,
    bbox: list[float],
    start: str | None = None,
    end: str | None = None,
    variables: list[str] | None = None,
    format: str | None = None,
    options: dict[str, str] | None = None,
    split: list[Split] | None = None,
    output: str = "geodaten-output",
) -> str:
    """Start the download on this computer in the background (no Slurm needed); returns an id.

    Check it with job_status and stop it with cancel. With split, the parts run one
    after another. Credentials come from this server's environment.
    """
    argv = _request(dataset, bbox, start, end, variables, format, options, split, output)
    log = Path(output) / "local-logs" / f"{dataset}_{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        # ponytail: POSIX process group and SIGINT; on Windows use
        # CREATE_NEW_PROCESS_GROUP and CTRL_BREAK_EVENT.
        proc = subprocess.Popen(
            [sys.executable, "-m", "geodaten", "download", *argv],
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    job_id = f"local-{proc.pid}"
    _LOCAL[job_id] = (proc, log)
    return f"Started {job_id}; log: {log}"


def _local(job_id: str) -> tuple[subprocess.Popen, Path]:
    try:
        return _LOCAL[job_id]
    except KeyError:
        raise ValueError(
            f"Unknown local job {job_id}; the server may have restarted, see OUTPUT/local-logs/"
        ) from None


def job_status(job_id: str) -> str:
    """State of a local download (local-<pid>: state and log tail) or a Slurm job (sacct)."""
    if not job_id.startswith("local-"):
        return slurm.status(job_id)
    proc, log = _local(job_id)
    code = proc.poll()
    state = {None: "RUNNING", 0: "COMPLETED", 130: "CANCELLED"}.get(code, f"FAILED (exit {code})")
    tail = log.read_text(errors="replace").splitlines()[-20:]
    return "\n".join([state, f"log: {log}", *tail]) + "\n"


def cancel(job_id: str) -> str:
    """Stop a local download (interrupted cleanly, rerun resumes) or scancel a Slurm job."""
    if not job_id.startswith("local-"):
        return slurm.cancel(job_id)
    proc, _ = _local(job_id)
    if proc.poll() is not None:
        return f"{job_id} already finished"
    proc.send_signal(signal.SIGINT)
    return f"Sent interrupt to {job_id}"


def main() -> None:
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("geodaten")
    for tool in (datasets, info, plan, download, submit, job_status, cancel):
        server.tool()(tool)
    server.run()
