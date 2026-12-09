"""Local CMIP6 definitions, distinct from live ESGF publication availability."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

from geodaten.common.errors import ConfigurationError
from geodaten.common.models import VariableSpec


@lru_cache(maxsize=1)
def _metadata() -> dict:
    resource = files("geodaten.downloader").joinpath("data", "cmip6.json")
    return json.loads(resource.read_text(encoding="utf-8"))


@lru_cache(maxsize=16)
def variable_specs(table: str) -> tuple[VariableSpec, ...]:
    tables = _metadata()["tables"]
    if table not in tables:
        raise ConfigurationError(
            f"Unknown bundled CMIP6 table {table!r}; choose from: " + ", ".join(tables)
        )
    return tuple(VariableSpec(*entry) for entry in tables[table])


def model_ids() -> tuple[str, ...]:
    return tuple(_metadata()["models"])
