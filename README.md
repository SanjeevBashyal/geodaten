# geodaten

`geodaten` downloads spatial and temporal subsets of global geospatial datasets through one Python API, CLI, Textual TUI, or QtPy GUI.

The package streams source assets, stages one logical slice at a time, and writes only these final formats:

- `tif`: one single-band Cloud Optimized GeoTIFF for each requested variable/time combination, mosaicked over the complete requested extent.
- `netcdf`: exactly one compressed NetCDF4 file for the complete request, written block by block and marked `CF-1.13`.
- `shp`: one ESRI Shapefile layer for each requested variable of a vector dataset, cropped to the extent in EPSG:4326 with its published attribute table.

Each dataset declares the formats it can produce, so a raster source never offers `shp` and a vector source never offers `tif` or `netcdf`. `geodaten info DATASET` lists them, and `--format` defaults to the first one.

Credentials are always supplied by the user through environment variables, an SDK's own configuration, the Python request, or a masked UI prompt. They are never written to filenames, logs, or manifests. The one exception is opt-in and GUI-only: the saved-inputs file described under [TUI and GUI](#tui-and-gui) stores whatever was typed into its credential fields.

## Supported datasets

| ID | Dataset family | Formats | Access |
| --- | --- | --- | --- |
| `soilgrids` | ISRIC SoilGrids | `tif`, `netcdf` | Public |
| `srtm` | NASA SRTMGL1 v3 via OpenTopography | `tif`, `netcdf` | Public object storage |
| `hydrosheds` | HydroSHEDS v1.1 core terrain | `tif`, `netcdf` | Public download |
| `merit_hydro` | MERIT Hydro and MERIT DEM | `tif`, `netcdf` | User Dropbox token and registered share password(s) |
| `esa_worldcover` | ESA WorldCover 2021 v200 | `tif`, `netcdf` | Public COG tiles |
| `glc_fcs30d` | GLC_FCS30D v2 land cover | `tif`, `netcdf` | Public Zenodo archive |
| `glim` | GLiM v1.1 global lithological map | `shp` | Public download |
| `gimms_lai4g` | GIMMS LAI4g v1.2 | `tif`, `netcdf` | Public Zenodo archive |
| `modis_lai` | MODIS LAI/FPAR C6.1 | `tif`, `netcdf` | NASA Earthdata account |
| `copernicus_lai` | Copernicus Global Land LAI 300 m v2 | `tif`, `netcdf` | Copernicus Data Space account |
| `era5_land` | ECMWF ERA5-Land hourly ARCO | `tif`, `netcdf` | CDS account and accepted licence |
| `chirps` | CHIRPS v3 daily precipitation | `tif`, `netcdf` | Public Zarr mirror |
| `chirts_era5` | CHIRTS-ERA5 daily temperature | `tif`, `netcdf` | Public Zarr mirror |
| `nex_gddp_cmip6` | NASA NEX-GDDP-CMIP6 | `tif`, `netcdf` | Public cloud archive |
| `cmip6_esgf` | Native CMIP6 via intake-esgf | `tif`, `netcdf` | Public ESGF federation |
| `sentinel2` | Sentinel-2 MSI Level-2A scenes | `tif` | Public Planetary Computer STAC |
| `landsat9` | Landsat 9 Collection 2 Level-2 scenes | `tif` | Public Planetary Computer STAC |

Run `geodaten info DATASET` for its variables, provider options, credential environment names, source, citation, and license.

## Installation

Python 3.12 or newer and the GDAL command-line programs (`gdalinfo`, `gdal_translate`, `gdalbuildvrt`, `gdalwarp`, `ogrinfo`, and `ogr2ogr`) are required. Install the complete package from this checkout with:

```bash
python -m pip install -e .
```

This installs every dataset adapter plus the CLI, TUI, and PySide6 GUI. Check the current machine and external GDAL programs with `geodaten doctor`.

## CLI

Discover a dataset before starting a large request:

```bash
geodaten datasets
geodaten info srtm
geodaten plan srtm --bbox 5 47 15 55 -v elevation --format tif
geodaten plan hydrosheds --bbox 5 47 15 55 -v flow_direction --format tif
```

Then run the same request as a download:

```bash
geodaten download srtm \
  --bbox 5 47 15 55 \
  -v elevation \
  --format tif \
  --output ./data
```

A static vector dataset is requested the same way, and its extent crop is written as a shapefile:

```bash
geodaten download glim \
  --bbox 79 26 90 31 \
  -v lithology \
  --output ./data
```

Temporal datasets additionally accept inclusive `--start` and `--end` values. Repeat `-v` for multiple variables and pass adapter-specific settings as `-O KEY=VALUE`; comma-separate values for a multi-value option. `WEST > EAST` represents an antimeridian-crossing bounding box where the selected source supports such a crop; `plan` reports a clear error otherwise.

Credentials are normally read from the environment or the source SDK's user configuration. Add `--prompt-credentials` to enter missing values without echoing secrets:

```bash
geodaten download modis_lai \
  --bbox 5 47 15 55 \
  --start 2024-01-01 --end 2024-01-31 \
  -v lai --prompt-credentials
```

ERA5-Land reads the caller's own CDS token from `CDSAPI_KEY`, `~/.cdsapirc`, a masked prompt, or `credentials={"cds_api_key": "..."}` in Python. Accept the ERA5-Land licence in the CDS before access. Its `hours` option selects UTC hours and `chunking=auto|geo|time` controls the ARCO layout. `auto` compares the requested fractions of the global grid and time axis: localized long requests use annual geo-chunked reads, while broad short requests use monthly time-chunked reads. Every block remains capped at 512 MiB decoded. The ARCO precipitation and radiation values are already hourly de-accumulated and are written without another conversion.

**Terrain → MERIT Hydro and DEM** downloads static 3 arc-second data (60°S–90°N). `dem` is the [original MERIT DEM](https://global-hydrodynamics.github.io/MERIT_DEM/); `elv` is hydrologically adjusted elevation from [MERIT Hydro](https://global-hydrodynamics.github.io/MERIT_Hydro/), alongside `dir`, `upa`, `upg`, `wth` and `hnd`. Register for access to the relevant share(s), then provide your own `DROPBOX_ACCESS_TOKEN` (Dropbox app scopes `files.metadata.read` and `sharing.read`), plus `MERIT_DEM_PASSWORD` for `dem` and/or `MERIT_HYDRO_PASSWORD` for Hydro layers. Secrets can also be entered in the masked credentials fields; these fields are never saved in GUI state. Planning lists files without downloading them. A small extent may still require an entire overlapping 30° archive when Dropbox does not publish separate tiles. Geodaten extracts only intersecting rasters and writes one TIFF per layer or one NetCDF. Split antimeridian extents into two requests.

```bash
geodaten download merit_hydro --bbox 85 26 87 28 -v dem -v dir --format netcdf
```

CHIRPS and CHIRTS-ERA5 require no account or API key. Planning resolves each public Zarr mirror's current immutable commit, which is reused for the matching download and recorded in the manifest. CHIRPS exposes `pr`; CHIRTS-ERA5 exposes `tasmax` and `tasmin`.

NASA NEX-GDDP-CMIP6 defaults to **spatial-subset-only downloads** from NASA NCSS. Full-year jobs use `time=all` on each annual file; shorter requests keep their exact date bounds. Intermittent failures get at most four attempts, alternating `netcdf4` and `netcdf3`, with cancellation-aware 1/2/4-second backoff. Only size-limit or timeout failures trigger smaller temporal requests (months, then progressively shorter periods); NASA storage/database failures do not trigger a flood of daily requests. If THREDDS discovery fails, planning may list metadata from the [anonymous AWS archive](https://registry.opendata.aws/nex-gddp-cmip6/), but still attempts NCSS spatial subsets. This does not authorise a global download.

After failed NCSS attempts, validated existing annual source caches may be reused. Otherwise the request stops without downloading a global file, unless **Allow full-global AWS downloads** is explicitly checked in GUI Options or `-O allow_full_download=true` is supplied in CLI/TUI options. This optional fallback uses the identical annual file, grid and version; legacy versions are never silently substituted. It streams complete annual files into the source cache and validates their size, ETag/checksum, version, variable and time coordinates before local cropping. **Opt-in fallback can be large** (about 440 MB for ACCESS-CM2 `pr`, 2015–2016), even for a small extent. The cache is under `--cache-dir` or the output directory's `.geodaten-cache`. Dates and horizontal stride are applied locally; outputs remain one TIFF per day/variable or one request-level NetCDF. No AWS credentials or new dependencies are needed. Retries cannot guarantee NASA's service availability.

`cmip6_esgf` lists table-defined variable candidates from bundled [CMIP6 CMOR metadata](https://github.com/PCMDI/cmip6-cmor-tables), including full names, units, and descriptions. Checkbox population, CLI `info`, and the TUI's **List variables** need no network access; model, member, and SSP changes do not fetch variable names. These are valid table definitions, not a promise that every model publishes every field. **Plan/Download checks the actual ESGF catalogue** for all selected variable/experiment combinations and fails explicitly for unavailable choices unless partial downloads are requested. Experiments (historical and SSPs) remain checkboxes. The GUI's searchable, editable model dropdown uses the complete bundled [CMIP6 source-id vocabulary](https://github.com/WCRP-CMIP/CMIP6_CVs), not NASA NEX's smaller list, and accepts custom identifiers absent from the snapshot. Existing saved model names still work. Select one model/member/table/grid per request. `table=day` is the default; choose another CMIP6 table such as `Amon`, `Lmon`, `Omon`, `3hr`, or `fx` for other frequencies or realms. Explicit CLI variable identifiers and tables are still checked against ESGF rather than restricted to the snapshot.

The compact metadata resource records its upstream commits, attribution, and licences. Maintainers can regenerate it with `python scripts/update_cmip6_metadata.py --tables-ref COMMIT --models-ref COMMIT` and include the updated snapshot in the next package release; users never need to fetch it at startup.

CMIP6 planning checks file-date coverage for each requested variable/experiment before writing outputs. If the primary catalogue lists only files outside the requested period or leaves file-span gaps, additional indices are searched for the same dataset identity and version. Recovered records must include published checksums and safe source paths. The resolved file list is reused during downloading and included in the source fingerprint; unrecoverable coverage fails during planning unless `--allow-partial` explicitly permits reported omissions. File-span checks use published metadata; they cannot certify missing values or unreported gaps inside an upstream file. OPeNDAP probes decode compressed metadata responses, so healthy gzip endpoints do not trigger unnecessary complete-file downloads.

```bash
geodaten info cmip6_esgf -O model=MPI-ESM1-2-HR -O table=Amon
geodaten download cmip6_esgf --bbox 5 47 15 55 --start 2000 --end 2000 \
  -O model=MPI-ESM1-2-HR -O table=Amon -v ta -v zg --format netcdf
geodaten download cmip6_esgf --bbox 5 47 15 55 --start 2000 --end 2050 \
  -O experiment=historical,ssp245,ssp585 -v pr --format netcdf
```

Pressure, depth, and other extra dimensions are preserved as coordinates in NetCDF or separate files in GeoTIFF. Experiments stay separate as a NetCDF coordinate or a filename component. Fixed fields have no artificial time axis. Geographic rectilinear fields are supported; irregular axes are resampled to an affine grid by nearest neighbour. Non-spatial series and curvilinear grids fail explicitly rather than being misrepresented as rasters. Sources are opened one file at a time and cropped lazily. Failed streaming replicas are retried, with recently healthy hosts preferred; if streaming fails, the provider tries the advertised HTTP download replicas, warns about full-file size, and validates NetCDF signatures and published checksums before caching. Only after those links fail, it queries the additional Solr catalogues known to `intake-esgf`, accepting new links only for the identical file path/version, checksum algorithm/digest, and published size when present. These bounded-time, paginated searches do not run during variable refreshes. HTTP errors identify the host, access method, and status even when wrapped by a download error. If all replicas are unavailable the request stops, unless `--allow-partial` explicitly permits reported omissions. Catalogue availability does not guarantee every published file is currently reachable or fits the supported raster geometry.

`sentinel2` and `landsat9` write **one GeoTIFF per variable per acquisition date**: every scene covering the extent on that date is reprojected and mosaicked into a single raster, so an extent spanning several MGRS tiles or WRS rows still yields one file rather than fragments. Grouping is by date because Landsat numbers adjacent rows of one pass seconds apart. Both offer an `rgb` variable that stacks red/green/blue into one three-band image with the matching colour interpretation, for loading straight into GIS; values stay native reflectance with the documented scale and offset, so the viewer applies its own stretch. `sentinel2` filters at 20% cloud by default while `landsat9` keeps every scene, since its 16-day revisit makes a discarded acquisition expensive; set `-O max_cloud_cover=` on either to change that.

Sentinel-2 scenes from processing baselines that require different reflectance offsets are not merged into one raster; the request stops with the affected date and baseline identifiers instead of producing radiometrically inconsistent values.

### HPC / Slurm

`--split variable` and/or `--split year` divide one request into parts (per variable, per calendar year; explicit `--start`/`--end` are needed for `year`). Without `--slurm` the parts run one after another; with `--slurm print|submit` they become one Slurm array task each:

```bash
geodaten download era5_land --bbox 80 26 89 31 --start 2000 --end 2020 \
  -v 2m_temperature -v total_precipitation --split variable --split year \
  --slurm submit --max-parallel 8 --sbatch=--partition=transfer --sbatch=--time=1-00:00:00
```

The job runs the same Python with `--export=ALL`, so credentials come from the submitting shell's environment and are never written to the script; `--prompt-credentials` is refused. Logs go to `OUTPUT/slurm-logs/`. Each part has its own output directory, so resubmitting the same command skips finished parts. `--max-parallel` caps the tasks running at once, to stay polite to upstream services. Per-year NetCDFs can be joined afterwards, e.g. with `cdo mergetime`.

### MCP server for AI agents

`pip install "geodaten[mcp]"` adds `geodaten-mcp`, a stdio MCP server with the tools `datasets`, `info`, `plan`, `download`, `submit`, `job_status` and `cancel`. `download` starts the request on the same computer as a background process (log in `OUTPUT/local-logs/`) and returns a `local-<pid>` id; `submit` sends it as a Slurm array job instead. `job_status` and `cancel` take either id; cancelling a local run interrupts it cleanly, so a rerun resumes. Only `submit` and Slurm ids need Slurm. Downloads never run inside the server, so long requests cannot time out a tool call.

Setup:

```bash
pip install -e ".[mcp]"                         # in the environment that runs geodaten
claude mcp add geodaten -- "$(which geodaten-mcp)"
claude mcp list                                 # geodaten should be connected
```

Other MCP clients take the same command in their JSON config:

```json
{"mcpServers": {"geodaten": {"command": "/path/to/env/bin/geodaten-mcp"}}}
```

Start a new agent session afterwards. The server and the jobs it starts inherit the environment of the shell that launched the agent, so export credentials there rather than writing them into the MCP config. Give the agent absolute `output` paths, because relative ones resolve against the server's working directory. On clusters where `PYTHONPATH` shadows the environment, register `env -u PYTHONPATH /path/to/env/bin/geodaten-mcp` instead.

Use `--allow-partial` only when an incomplete source coverage is acceptable. Existing validated outputs are reused unless `--overwrite` is set. A temporal request containing literal `latest` deliberately refreshes discovery and outputs; use explicit dates for reproducible resume. `--workers` is a provider concurrency hint, currently used mainly to size connection pools; a provider may still run safely in sequence.

## Python API

```python
from pathlib import Path

from geodaten import BBox, DownloadRequest, DownloadService, OutputFormat

request = DownloadRequest(
    dataset="srtm",
    bbox=BBox(west=5, south=47, east=15, north=55),
    variables=("elevation",),
    output_format=OutputFormat.TIF,
    output_dir=Path("data"),
)

service = DownloadService()
plan = service.plan(request)
result = service.download(request)
print(result.outputs, result.manifest)
```

For a credentialed adapter, pass only your own values in `credentials={...}`. The accepted keys are listed by `geodaten info DATASET`. The exported `CancellationToken` and `ProgressCallback` can be supplied to `download()` by long-running applications.

## TUI and GUI

```bash
geodaten-tui
geodaten-gui
```

Both interfaces collect the dataset, variables, WGS84 extent, dates, output format/directory, provider options, and user credentials. The CLI and TUI also expose the provider worker hint; the GUI uses the safe package default. The GUI controller uses QtPy with PySide6 and loads the packaged Qt Designer file at `geodaten/gui/download.ui`.

The GUI remembers its inputs. Starting a plan or download and closing the window both write `geodaten.json` to `$XDG_CONFIG_HOME/geodaten/` (`~/.config/geodaten/` by default, or wherever `GEODATEN_STATE` points), and the next launch restores the group, dataset, variables, extent, dates, format, output directory, and provider options. Variables, options, and credentials are kept per dataset, so switching datasets and coming back preserves each one's selections.

**This file stores credentials in clear text.** It is written with `0600` permissions and kept in the configuration directory rather than the working directory so it cannot be committed by accident, but anyone who can read the file can read the keys. Leave the credential fields empty to keep using environment variables or an SDK's own configuration instead; empty fields are not written. Delete the file to clear everything it holds.

## Output layout and large requests

Each new request uses a readable directory such as:

```text
OUTPUT/nex_gddp_cmip6/lon_85_to_87__lat_26_to_28__data_2015-01-01_to_2016-12-31__requested_20261210T170000Z/
```

Longitude is west-to-east and latitude is south-to-north; negative signs and coordinate precision are preserved, including west-greater-than-east antimeridian extents. Dates describe the requested data period (or `static` for datasets without time); `earliest`/`latest` remain readable when used. `requested_...Z` records the first request's UTC time, not each retry's time. Requests created within the same second receive numeric suffixes if needed.

A small credential-free `.request.json` identity record is reserved before writing data, so matching retries, overwrites, and interrupted downloads reuse the same folder and timestamp. Variables, format, options, partial-download policy, output schema, and immutable source identity still distinguish requests internally, without hashes in directory names. A literal `latest` keeps one refreshable root while the writer revalidates the source. Credentials, worker hints, cache locations, and output paths remain excluded from request identity. Completed provenance is stored in `manifest.json`. Existing hashed directories are neither renamed nor automatically migrated; new requests use the readable layout. Output filenames (including internal fingerprints where already used) and cache paths are unchanged. Files are first written to a temporary path and atomically moved into place only after validation.

Keep `.request.json` with the outputs when copying or backing them up; missing or invalid identity records cause a new directory to be allocated, leaving existing files untouched.

Raster transfers and conversions use streaming I/O and GDAL virtual rasters. NetCDF data are compressed and appended in bounded raster windows, so memory use stays bounded by the processing block. Source services may still impose request-size, rate, date-range, account, or beta-service limits, so use `plan` before large jobs.

To **resume**, rerun the same request with the same cache and without `--overwrite`. All providers reuse completed download units at their natural boundaries (files, tiles, archive members, annual subsets, Zarr blocks or scene mosaics). Ordinary HTTP file transfers also continue interrupted bodies when the server returns a matching byte range and a strong ETag or verified revision. Otherwise only the interrupted unit is fetched again. Discovery may still run, and unversioned `latest` requests refresh without reusing request-scoped checkpoints; use explicit dates for those sources.

Validated TIFFs and complete outputs are reused. An unfinished NetCDF is rebuilt from cached units and is never published in an incomplete state. Keep the cache until the request succeeds: checkpoints may use substantial disk space and are removed after successful output. Reusable source files such as MERIT archives remain cached. Use `--cache` to choose another cache location.

A `shp` request writes the whole `.shp`/`.shx`/`.dbf`/`.prj`/`.cpg` set for each layer, all of which are listed in the manifest; the set is built beside the target and moved in together, and a retry reuses a validated complete set without restaging. Vector sources that ship as one large archive are cropped locally, so the source is cached below `--cache` and reused by later extents; `geodaten info glim` documents the options that relocate, reuse, or discard it.

## Development

```bash
python -m pytest -q
python -m build
```

Tests mock remote catalogs and authentication. Live downloads are intentionally not required, because users must provide and authorize their own service accounts.
