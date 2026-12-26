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
