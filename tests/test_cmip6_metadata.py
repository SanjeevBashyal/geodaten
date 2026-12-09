from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
import requests

from geodaten.downloader.cmip6_metadata import _metadata, model_ids, variable_specs
from scripts.update_cmip6_metadata import snapshot


def test_snapshot_is_complete_versioned_and_attributed():
    metadata = _metadata()
    assert {"day", "Amon", "Lmon", "Omon", "3hr", "fx", "Ofx"} <= metadata["tables"].keys()
    assert "grids" not in metadata["tables"]
    assert len(metadata["tables"]) > 40
    assert len(model_ids()) > 100
    assert {"EC-Earth3", "EC-Earth3-CC", "MPI-ESM1-2-HR"} <= set(model_ids())
    assert model_ids() == tuple(sorted(set(model_ids())))
    for source in metadata["sources"]:
        assert len(source["revision"]) == 40
        assert source["license"] and source["changes"]
    for table in metadata["tables"]:
        variables = variable_specs(table)
        assert variables
        assert len({variable.id for variable in variables}) == len(variables)
        assert all(variable.id and variable.title for variable in variables)


def test_metadata_loads_without_network_even_with_empty_memory_caches(monkeypatch):
    monkeypatch.setattr(requests.Session, "request", lambda *_args, **_kwargs: pytest.fail("Metadata must load offline"))
    _metadata.cache_clear()
    variable_specs.cache_clear()
    first = variable_specs("day")
    assert first is variable_specs("day")
    assert model_ids()


class Archive:
    def __init__(self, content):
        self.content = content

    def getmembers(self):
        return [SimpleNamespace(name=name) for name in self.content]

    def extractfile(self, member):
        value = self.content[member.name]
        return io.BytesIO((value if isinstance(value, str) else json.dumps(value)).encode())


def test_generator_uses_published_names_and_excludes_non_data_tables():
    tables = Archive({
        "tables-sha/Tables/CMIP6_day.json": {"variable_entry": {
            "internal": {"out_name": "published", "long_name": "Published variable", "units": "K", "comment": "Description"},
            "other": {"standard_name": "air_temperature"},
        }},
        "tables-sha/Tables/CMIP6_grids.json": {"variable_entry": {"not_data": {}}},
        "tables-sha/LICENSE.md": "PCMDI licence text",
    })
    models = Archive({
        "models-sha/CMIP6_source_id.json": {"source_id": {"Model-B": {}, "Model-A": {}}},
        "models-sha/CMIP6_table_id.json": {"table_id": ["day"]},
        "models-sha/LICENSE.md": "CV attribution text",
    })
    result = snapshot(tables, models)
    assert set(result["tables"]) == {"day"}
    assert result["tables"]["day"] == [
        ["other", "air temperature", None, "air_temperature", ""],
        ["published", "Published variable", "K", None, "Description"],
    ]
    assert result["models"] == ["Model-A", "Model-B"]
    assert [source["license"] for source in result["sources"]] == ["PCMDI licence text", "CV attribution text"]


def test_generator_does_not_accept_empty_metadata():
    tables = Archive({"tables-sha/LICENSE.md": "Licence"})
    models = Archive({
        "models-sha/CMIP6_source_id.json": {"source_id": {}},
        "models-sha/CMIP6_table_id.json": {"table_id": []},
        "models-sha/LICENSE.md": "Licence",
    })
    with pytest.raises(ValueError, match="empty"):
        snapshot(tables, models)
