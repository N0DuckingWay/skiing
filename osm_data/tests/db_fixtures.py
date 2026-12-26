"""Helpers for tests that need PostgreSQL: a database of their own, and a small made-up map to load.

The tests are skipped where no server answers, as in Claude's sandbox and in CI. They never touch the
database "skiing": every test works in a new one, which is dropped afterwards.
"""

import itertools
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import geopandas as gpd
import pytest
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import load_database as ld  # noqa: E402

# Columns of the made-up layers: those that the loader, its indexes and the ski views read.
TAGS = ["name", "piste_name", "piste_type", "piste_difficulty", "piste_grooming", "piste_oneway", "gladed", "aerialway",
        "landuse", "merged_ids", "merge_conflicts", "other_tags"]
SNAPSHOT = "2026-01-01T00:00:00Z"
_numbers = itertools.count(1)


def server_answers() -> bool:
    """Whether PostgreSQL and the tools of the loader are there and the server takes connections."""
    try:
        return shutil.which("ogr2ogr") is not None and subprocess.run([ld.find_tool("pg_isready"), "-q"]).returncode == 0
    except SystemExit:
        return False


needs_database = pytest.mark.skipif(not server_answers(), reason="needs a running PostgreSQL server and ogr2ogr")


@contextmanager
def temp_database() -> Iterator[str]:
    """Give a name for a new database, and drop the database at the end.

    Yields:
        The name. The database does not exist yet; ld.ensure_database makes it.
    """
    name, psql = f"skiing_test_{os.getpid()}_{next(_numbers)}", ld.find_tool("psql")
    try:
        yield name
    finally:
        ld.sql(psql, "postgres", f"DROP DATABASE IF EXISTS {name} WITH (FORCE);")


def query(dbname: str, text: str) -> list[list[str]]:
    """Ask a database.

    Args:
        dbname: Its name.
        text: A SELECT.

    Returns:
        The rows, each a list of texts ("" for NULL).
    """
    return [row.split("|") for row in ld.sql(ld.find_tool("psql"), dbname, text).splitlines()]


def square(x: float, y: float, side: float = 0.002) -> shapely.MultiPolygon:
    """A square with its south-west corner at a longitude and latitude; side is in degrees."""
    return shapely.MultiPolygon([shapely.box(x, y, x + side, y + side)])


def write_map(path: Path, lines: list[dict], areas: list[dict], snapshot: str = SNAPSHOT) -> Path:
    """Write a stand-in for ski_nature_merged.gpkg with its record.

    Rows get their fid by place, from 1, in each layer: the first line and the first area have the same.

    Args:
        path: The GeoPackage; written anew.
        lines: Rows of the layer lines: osm_id, geometry and any of TAGS.
        areas: Rows of the layer multipolygons: osm_id or osm_way_id, geometry and any of TAGS.
        snapshot: The moment the map is of.

    Returns:
        The path.
    """
    path.unlink(missing_ok=True)
    rows = {"points": [], "lines": lines, "multilinestrings": [], "multipolygons": areas, "other_relations": []}
    kinds = {"points": "Point", "lines": "Unknown", "multilinestrings": "MultiLineString", "multipolygons": "MultiPolygon",
             "other_relations": "GeometryCollection"}
    for layer, content in rows.items():
        columns = ["osm_id", *(["osm_way_id"] if layer == "multipolygons" else []), *TAGS]
        frame = gpd.GeoDataFrame({c: [row.get(c) for row in content] for c in columns}, dtype=object,
                                 geometry=[row["geometry"] for row in content], crs="EPSG:4326")
        frame.to_file(path, layer=layer, driver="GPKG", engine="pyogrio", geometry_type=kinds[layer])
    path.with_suffix(".json").write_text(json.dumps({"input_snapshot": snapshot}))
    return path
