"""MCP server that lets AI agents list, plan, and submit geodaten Slurm downloads.

Run ``geodaten-mcp`` (stdio). Every tool goes through the CLI, so validation is
the same; downloads run only as Slurm jobs, never inside this process.
"""

from __future__ import annotations

import contextlib
import io
from typing import Literal

from geodaten import cli, slurm

Split = Literal["variable", "year"]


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


def job_status(job_id: str) -> str:
    """Slurm state, elapsed time, and exit code of a submitted job and its array tasks."""
    return slurm.status(job_id)


def main() -> None:
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("geodaten")
    for tool in (datasets, info, plan, submit, job_status):
        server.tool()(tool)
    server.run()
