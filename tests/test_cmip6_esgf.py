from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from geodaten.common.errors import ConfigurationError, DownloadError
from geodaten.common.models import BBox, DownloadRequest, OutputFormat, RasterSlice, TimeRange
from geodaten.common.writers import NetCDFWriter, TiffWriter
from geodaten.common.progress import CancellationToken
from geodaten.downloader.cmip6_esgf import Cmip6EsgfProvider, _block_ranges


class Column(list):
    def dropna(self) -> "Column":
        return Column(value for value in self if value is not None)

    def unique(self) -> list[object]:
        return list(dict.fromkeys(self))


class Frame:
    def __init__(self, *, grids: tuple[str, ...] = ("gn",), variables: tuple[str, ...] = ("tas",), experiments: tuple[str, ...] = ("historical",)) -> None:
        count = max(len(grids), len(variables), len(experiments)) if grids else 0
        self.columns = {
            "id": Column([f"CMIP6.dataset.{index}.v1"] for index in range(count)),
            "key": Column(f"key-{index}" for index in range(count)),
            "source_id": Column("Model" for _ in range(count)),
            "member_id": Column("r1i1p1f1" for _ in range(count)),
            "table_id": Column("day" for _ in range(count)),
            "grid_label": Column(grids[index % len(grids)] for index in range(count)),
            "variable_id": Column(variables[index % len(variables)] for index in range(count)),
            "experiment_id": Column(experiments[index % len(experiments)] for index in range(count)),
        }

    def __getitem__(self, name: str) -> Column:
        return self.columns[name]

    def __len__(self) -> int:
        return len(self.columns["grid_label"])

    def to_dict(self, _orient):
        return [{key: values[index] for key, values in self.columns.items()} for index in range(len(self))]


class Catalog:
    def __init__(self, datasets: dict[str, object], *, grids: tuple[str, ...] = ("gn",), variables: tuple[str, ...] = ("tas",), experiments: tuple[str, ...] = ("historical",)) -> None:
        self.df = Frame(grids=grids, variables=variables, experiments=experiments)
        self.datasets = datasets
        self.search_kwargs: dict[str, object] = {}
        self.dataset_kwargs: dict[str, object] = {}
        self.file_info_calls = 0

    def search(self, **kwargs: object) -> "Catalog":
        self.search_kwargs = kwargs
        return self

    def to_dataset_dict(self, **kwargs: object) -> dict[str, object]:
        self.dataset_kwargs = kwargs
        return self.datasets

    def _get_file_info(self, **_kwargs):
        self.file_info_calls += 1
        return [{"key": row["key"], "path": f"CMIP6/{row['experiment_id']}_{row['variable_id']}_19000101-23001231.nc"}
                for row in self.df.to_dict("records")]


class Config:
    def __init__(self) -> None:
        self.settings: dict[str, object] = {}

    def set(self, **kwargs: object):
        self.settings = kwargs
        return nullcontext()

    def get(self, _name, default=None):
        return default


def request(*, grid: str | None = None, variable: str = "tas", table: str = "day") -> DownloadRequest:
    options = {
        "model": "MPI-ESM1-2-HR",
        "experiment": "historical",
        "member": "r1i1p1f1",
        "table": table,
    }
    if grid is not None:
        options["grid"] = grid
    return DownloadRequest(
        dataset="cmip6_esgf",
        bbox=BBox(-0.6, -0.6, 0.6, 0.6),
        time=TimeRange("2000-01-01", "2000-01-02"),
        variables=(variable,),
        output_format=OutputFormat.TIF,
        output_dir=Path("output"),
        options=options,
        workers=3,
    )


def module(catalog: Catalog) -> SimpleNamespace:
    config = Config()
    return SimpleNamespace(conf=config, ESGFCatalog=lambda: catalog)


def test_esgf_plan_searches_one_arbitrary_member_and_records_identity(monkeypatch) -> None:
    catalog = Catalog({})
    intake = module(catalog)
    provider = Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_module", lambda: intake)
    monkeypatch.setattr(provider, "_datasets", lambda *_args: iter(catalog.datasets.values()))

    plan = provider.plan(request())

    assert catalog.search_kwargs["project"] == "CMIP6"
    assert catalog.search_kwargs["source_id"] == "MPI-ESM1-2-HR"
    assert catalog.search_kwargs["variant_label"] == "r1i1p1f1"
    assert catalog.search_kwargs["variable_id"] == ["tas"]
    assert catalog.search_kwargs["file_start"] == "2000-01-01"
    assert plan.details["grid"] == "gn"
    assert plan.source_identity.startswith("esgf:")
    assert intake.conf.settings["num_threads"] == 3
    assert intake.conf.settings["prefer_streaming"] is True


def test_esgf_plan_requires_an_unambiguous_grid(monkeypatch) -> None:
    provider = Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_module", lambda: module(Catalog({}, grids=("gn", "gr"))))
    with pytest.raises(ConfigurationError, match="multiple grids"):
        provider.plan(request())


def test_esgf_slices_crop_reordered_longitudes_and_use_streaming(monkeypatch, tmp_path) -> None:
    xr = pytest.importorskip("xarray")
    values = np.arange(18, dtype="float32").reshape(2, 3, 3)
    dataset = xr.Dataset(
        {"tas": (("time", "lat", "lon"), values, {"units": "K"})},
        coords={
            "time": np.asarray(("2000-01-01", "2000-01-02"), dtype="datetime64[D]"),
            "lat": [-1.0, 0.0, 1.0],
            "lon": [0.0, 1.0, 359.0],
        },
    )
    catalog = Catalog({"tas": dataset})
    intake = module(catalog)
    provider = Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_module", lambda: intake)
    monkeypatch.setattr(provider, "_datasets", lambda *_args: iter(catalog.datasets.values()))
    item = request()
    provider.plan(item)

    iterator = provider.slices(item, tmp_path, lambda _event: None, CancellationToken())
    block = next(iterator)
    assert len(block.times) == 2
    assert block.dimensions == {
        "model": "MPI-ESM1-2-HR",
        "experiment": "historical",
        "member": "r1i1p1f1",
        "grid": "gn",
    }
    with __import__("rasterio").open(block.source) as raster:
        assert (raster.count, raster.height, raster.width) == (2, 3, 3)
        assert raster.bounds.left == pytest.approx(-1.5)
        assert raster.bounds.right == pytest.approx(1.5)
    with pytest.raises(StopIteration):
        next(iterator)
    assert not Path(block.source).exists()


def test_esgf_blocks_are_memory_bounded() -> None:
    assert list(_block_ranges(5, MAX_CELLS := 512 * 1024 * 1024 // 4)) == [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
    ]
    assert MAX_CELLS > 0


def test_variable_candidates_are_local_cached_and_table_specific(monkeypatch) -> None:
    provider = Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_module", lambda: pytest.fail("Variable display must not query ESGF"))
    variables = provider.available_variables({"table": "Amon"})
    assert {"tas", "clt", "ta", "zg", "huss"} <= {v.id for v in variables}
    assert provider.cached_variables({"table": "Amon"}) is variables
    assert provider.available_variables({"table": "Lmon"}) != variables


def test_bundled_names_units_and_descriptions_are_available_offline(monkeypatch) -> None:
    provider = Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_module", lambda: pytest.fail("Variable display must not query ESGF"))
    variables = {v.id: v for v in provider.available_variables({})}
    assert len(variables) > 4
    assert variables["clt"].title == "Total Cloud Cover Percentage"
    assert variables["clt"].units == "%"
    assert variables["tas"].units == "K"
    assert variables["tas"].description


def test_new_variables_are_validated_against_the_actual_catalogue(monkeypatch) -> None:
    provider = Cmip6EsgfProvider()
    catalog = Catalog({}, variables=("mrro",))
    monkeypatch.setattr(provider, "_module", lambda: module(catalog))
    plan = provider.plan(request(variable="mrro", table="Lmon"))
    assert plan.details["table"] == "Lmon"
    assert catalog.search_kwargs["variable_id"] == ["mrro"]
    provider.plan(request(variable="mrro", table="3hr"))
    assert catalog.search_kwargs["table_id"] == "3hr"
    with pytest.raises(ConfigurationError, match="unavailable"):
        provider.plan(request(variable="notPublished"))
    with pytest.raises(ConfigurationError, match="identifier"):
        provider.validate(request(variable="bad/name"))


def test_pressure_levels_survive_tiff_and_netcdf_output(monkeypatch, tmp_path) -> None:
    xr = pytest.importorskip("xarray")
    netcdf = pytest.importorskip("netCDF4")
    dataset = xr.Dataset(
        {"ta": (("time", "plev", "lat", "lon"), np.ones((2, 2, 3, 3), "float32"), {"units": "K"})},
        coords={
            "time": np.asarray(("2000-01-01", "2000-01-02"), dtype="datetime64[D]"),
            "plev": ("plev", [85000.0, 50000.0], {"units": "Pa", "positive": "down"}),
            "lat": [-1.0, 0.0, 1.0],
            "lon": [-1.0, 0.0, 1.0],
        },
    )
    provider = Cmip6EsgfProvider()
    catalog = Catalog({"ta": dataset}, variables=("ta",))
    monkeypatch.setattr(provider, "_module", lambda: module(catalog))
    monkeypatch.setattr(provider, "_datasets", lambda *_args: iter(catalog.datasets.values()))
    item = replace(request(variable="ta", table="Amon"), output_dir=tmp_path / "output")
    nc_writer = NetCDFWriter(item)
    tif_writer = TiffWriter(item)
    levels = []
    for block in provider.slices(item, tmp_path, lambda _e: None, CancellationToken()):
        levels.append(block.dimensions["plev"])
        nc_writer.write(block)
        tif_writer.write(block)
    assert levels == [85000.0, 50000.0]
    assert len(tif_writer.close()) == 4
    (output,) = nc_writer.close()
    with netcdf.Dataset(output) as result:
        assert result.variables["plev"][:].tolist() == levels
        assert result.variables["plev"].units == "Pa"
        assert result.variables["plev"].positive == "down"
        assert result.variables["ta"].shape[-2:] == (3, 3)


def test_fixed_variables_have_no_artificial_time_axis(monkeypatch, tmp_path) -> None:
    xr = pytest.importorskip("xarray")
    dataset = xr.Dataset(
        {"orog": (("lat", "lon"), np.ones((3, 3), "float32"))},
        coords={"lat": [-1.0, 0.0, 1.0], "lon": [-1.0, 0.0, 1.0]},
    )
    catalog = Catalog({"orog": dataset}, variables=("orog",))
    provider = Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_module", lambda: module(catalog))
    monkeypatch.setattr(provider, "_datasets", lambda *_args: iter(catalog.datasets.values()))
    iterator = provider.slices(request(variable="orog", table="fx"), tmp_path, lambda _e: None, CancellationToken())
    block = next(iterator)
    assert isinstance(block, RasterSlice)
    assert block.time is None
    assert catalog.search_kwargs["file_start"] is None
    assert catalog.search_kwargs["file_end"] is None
    with pytest.raises(StopIteration):
        next(iterator)


def test_unknown_bundled_table_is_actionable() -> None:
    provider = Cmip6EsgfProvider()
    with pytest.raises(ConfigurationError, match="Unknown bundled CMIP6 table"):
        provider.available_variables({"table": "not_a_table"})


def test_custom_model_identifiers_are_checked_by_esgf_not_the_snapshot(monkeypatch) -> None:
    catalog = Catalog({})
    provider = Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_module", lambda: module(catalog))
    item = request()
    provider.plan(replace(item, options={**item.options, "model": "Future-Model"}))
    assert catalog.search_kwargs["source_id"] == "Future-Model"
    provider.plan(replace(item, options={**item.options, "table": "FutureTable"}))
    assert catalog.search_kwargs["table_id"] == "FutureTable"
    with pytest.raises(ConfigurationError, match="Invalid experiment"):
        provider.validate(replace(item, options={**item.options, "experiment": ("not_an_experiment",)}))


def test_subdaily_non_gregorian_times_are_preserved(monkeypatch, tmp_path) -> None:
    xr = pytest.importorskip("xarray")
    cftime = pytest.importorskip("cftime")
    times = (cftime.Datetime360Day(2000, 1, 1, 3), cftime.Datetime360Day(2000, 1, 1, 6))
    dataset = xr.Dataset(
        {"huss": (("time", "lat", "lon"), np.ones((2, 3, 3), "float32"))},
        coords={"time": list(times), "lat": [-1.0, 0.0, 1.0], "lon": [-1.0, 0.0, 1.0]},
    )
    dataset.time.encoding["calendar"] = "360_day"
    provider = Cmip6EsgfProvider()
    monkeypatch.setattr(provider, "_module", lambda: module(Catalog({"huss": dataset}, variables=("huss",))))
    monkeypatch.setattr(provider, "_datasets", lambda *_args: iter((dataset,)))
    iterator = provider.slices(request(variable="huss", table="3hr"), tmp_path, lambda _e: None, CancellationToken())
    block = next(iterator)
    assert block.times == times
    assert block.attrs["calendar"] == "360_day"
    iterator.close()


def test_cli_info_uses_catalogue_options(monkeypatch, capsys) -> None:
    import json
    import geodaten.cli as cli
    from geodaten.downloader.registry import get_provider
    from geodaten.common.models import VariableSpec

    provider = get_provider("cmip6_esgf")
    seen = []

    def variables(options):
        seen.append(options)
        return (VariableSpec("mrro", "Runoff"), VariableSpec("zg", "Geopotential height"))

    monkeypatch.setattr(provider, "available_variables", variables)
    assert cli.main(["info", "cmip6_esgf", "-O", "table=Amon"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert seen == [{"table": "Amon"}]
    assert [v["id"] for v in result["variables"]] == ["mrro", "zg"]


def test_catalogue_date_filters_include_entire_requested_year(monkeypatch) -> None:
    provider = Cmip6EsgfProvider()
    catalog = Catalog({})
    monkeypatch.setattr(provider, "_module", lambda: module(catalog))
    item = replace(request(table="Amon"), time=TimeRange("2000", "2000"))
    provider.plan(item)
    assert catalog.search_kwargs["file_start"] == "2000-01-01"
    assert catalog.search_kwargs["file_end"] == "2000-12-31"
