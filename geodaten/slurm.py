"""Split one request into Slurm array tasks, and submit or inspect the job."""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from geodaten.common.errors import ConfigurationError, GeodatenError
from geodaten.common.models import DownloadRequest, TimeRange

_DATE = re.compile(r"\d{4}(-\d\d){0,2}")
_FIRST = {4: "", 7: "-01", 10: "-01-01"}
_LAST = {4: "", 7: "-12", 10: "-12-31"}


def _years(time: TimeRange | None) -> list[TimeRange]:
    if time is None:
        raise ConfigurationError("--split year needs a temporal dataset")
    start, end = time.start, time.end
    if not (_DATE.fullmatch(start) and _DATE.fullmatch(end)):
        raise ConfigurationError(
            "--split year needs explicit --start and --end (YYYY, YYYY-MM or YYYY-MM-DD), "
            "not earliest/latest"
        )
    first, last = int(start[:4]), int(end[:4])
    if first > last:
        raise ConfigurationError("--start must not be after --end")
    return [
        TimeRange(
            start if year == first else f"{year}{_FIRST[len(start)]}",
            end if year == last else f"{year}{_LAST[len(end)]}",
        )
        for year in range(first, last + 1)
    ]


def split(request: DownloadRequest, by: Sequence[str]) -> list[DownloadRequest]:
    """One request per variable and/or calendar year; the request itself if ``by`` is empty."""
    requests = [request]
    if "variable" in by:
        requests = [replace(item, variables=(name,)) for item in requests for name in item.variables]
    if "year" in by:
        requests = [replace(item, time=time) for item in requests for time in _years(item.time)]
    return requests


def script(
    argv: Sequence[str],
    tasks: int,
    max_parallel: int,
    sbatch_args: Sequence[str],
    log_dir: Path,
    name: str,
) -> str:
    """An sbatch array script whose task N runs ``geodaten <argv> --task-id N``.

    It carries no credentials: tasks read them from the exported environment.
    """
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=geodaten-{name}",
        f"#SBATCH --array=0-{tasks - 1}%{max_parallel}",
        "#SBATCH --export=ALL",
        f"#SBATCH --output={log_dir}/%x_%A_%a.log",
        *(f"#SBATCH {arg}" for arg in sbatch_args),
        shlex.join([sys.executable, "-m", "geodaten", *argv]) + " --task-id $SLURM_ARRAY_TASK_ID",
    ]
    return "\n".join(lines) + "\n"


def submit(text: str, log_dir: Path) -> str:
    """Submit ``text`` with sbatch and return the job id."""
    log_dir.mkdir(parents=True, exist_ok=True)  # Slurm opens the log before the job starts
    done = subprocess.run(["sbatch", "--parsable"], input=text, capture_output=True, text=True)
    if done.returncode:
        raise GeodatenError(f"sbatch failed: {done.stderr.strip()}")
    return done.stdout.strip().split(";")[0]


def _job_id(job_id: str) -> str:
    if not re.fullmatch(r"\d+(_\d+)?", job_id):
        raise ValueError(f"Not a Slurm job id: {job_id!r}")
    return job_id


def status(job_id: str) -> str:
    """sacct state of a job and its array tasks."""
    done = subprocess.run(
        ["sacct", "-X", "-P", "-j", _job_id(job_id), "--format=JobID,State,Elapsed,ExitCode"],
        capture_output=True,
        text=True,
    )
    if done.returncode:
        raise GeodatenError(f"sacct failed: {done.stderr.strip()}")
    return done.stdout


def cancel(job_id: str) -> str:
    """scancel a job (or one array task, JOB_TASK)."""
    done = subprocess.run(["scancel", _job_id(job_id)], capture_output=True, text=True)
    if done.returncode:
        raise GeodatenError(f"scancel failed: {done.stderr.strip()}")
    return f"Cancelled Slurm job {job_id}"
