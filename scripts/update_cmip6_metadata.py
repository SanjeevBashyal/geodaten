"""Regenerate the bundled CMIP6 definitions; this is never run by the application."""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


TABLES_REPO = "PCMDI/cmip6-cmor-tables"
TABLES_REF = "087fe45d21c082e28723e0f930e4266abe91b853"
MODELS_REPO = "WCRP-CMIP/CMIP6_CVs"
MODELS_REF = "78a465a7dabb01e357928ea223bc5da871a6e6dc"
OUTPUT = Path(__file__).resolve().parents[1] / "geodaten/downloader/data/cmip6.json"


def archive(repo: str, revision: str) -> tarfile.TarFile:
    request = Request(f"https://codeload.github.com/{repo}/tar.gz/{revision}", headers={"User-Agent": "geodaten-metadata"})
    with urlopen(request, timeout=30) as response:
        return tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")


def snapshot(tables: tarfile.TarFile, models: tarfile.TarFile) -> dict:
    result = {"fields": ["id", "title", "units", "standard_name", "description"], "tables": {}}
    table_file = next(member for member in models.getmembers() if member.name.endswith("/CMIP6_table_id.json"))
    table_ids = json.load(models.extractfile(table_file))["table_id"]
    for member in sorted(tables.getmembers(), key=lambda item: item.name):
        path = Path(member.name)
        if path.parent.name != "Tables" or not path.name.startswith("CMIP6_") or path.suffix != ".json":
            continue
        table = path.stem.removeprefix("CMIP6_")
        if table not in table_ids:
            continue
        content = json.load(tables.extractfile(member))
        if "variable_entry" not in content:
            continue
        entries = {}
        for identifier, entry in sorted(content["variable_entry"].items()):
            identifier = entry.get("out_name") or identifier
            entries[identifier] = [
                identifier,
                entry.get("long_name") or entry.get("standard_name", "").replace("_", " ") or identifier,
                entry.get("units") or None,
                entry.get("standard_name") or None,
                entry.get("comment") or "",
            ]
        result["tables"][table] = [entries[key] for key in sorted(entries)]
    model_file = next(member for member in models.getmembers() if member.name.endswith("/CMIP6_source_id.json"))
    result["models"] = sorted(json.load(models.extractfile(model_file))["source_id"])
    result["sources"] = []
    for repo, files in ((TABLES_REPO, tables), (MODELS_REPO, models)):
        license_file = next(member for member in files.getmembers() if Path(member.name).name.lower().startswith("license"))
        result["sources"].append({
            "repository": f"https://github.com/{repo}",
            "revision": Path(license_file.name).parts[0].rsplit("-", 1)[-1],
            "license": files.extractfile(license_file).read().decode("utf-8"),
            "changes": "Selected variable definitions and source identifiers, reordered and compacted for geodaten.",
        })
    if not result["tables"] or not result["models"]:
        raise ValueError("CMIP6 metadata snapshot is empty")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-ref", default=TABLES_REF)
    parser.add_argument("--models-ref", default=MODELS_REF)
    args = parser.parse_args()
    with archive(TABLES_REPO, args.tables_ref) as tables, archive(MODELS_REPO, args.models_ref) as models:
        data = snapshot(tables, models)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as staging:
        temporary = Path(staging) / OUTPUT.name
        temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        temporary.replace(OUTPUT)
    print(f"Bundled {len(data['tables'])} tables and {len(data['models'])} models ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
