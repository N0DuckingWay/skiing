"""Tests for load_database.py: the elevation columns of the ski views, the check for old files and
the tables of the elevation layers.

Nothing here needs PostgreSQL: the views are checked as SQL text, and a stand-in for psql writes
down what ogr2ogr sends it.

Run with:  python -m pytest osm_data/tests
"""

import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import load_database as ld  # noqa: E402
import test_elevation as te  # noqa: E402
from elevation import BAND_COLUMNS, file_signature  # noqa: E402


def elevation_gpkg(path: Path, columns: list[str]) -> Path:
    """Make a stand-in for ski_elevation.gpkg: an SQLite file with an empty way_elevation table.

    Args:
        path: Where to write it.
        columns: Names of the table's columns.

    Returns:
        The path.
    """
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE way_elevation ({', '.join(columns)})")
    con.commit()
    con.close()
    return path


def test_line_views_carry_the_slope_bands():
    with_terrain, without = ld.views(True), ld.views(False)
    for name in ("runs", "run_routes", "lifts"):
        for col in ("slope_over_30_pct", "along_over_30_pct", "along_10_20_pct"):
            assert f"e.{col}" in with_terrain[name] and f"NULL::float8 AS {col}" in without[name]
    assert "slope_over_30_pct" not in with_terrain["resorts"] and "along_over_30_pct" not in with_terrain["resorts"]


def test_run_area_view_carries_the_steepness():
    with_terrain, without = ld.views(True), ld.views(False)
    for col in ("slope_mean_deg", "slope_p90_deg", "p90_grade_pct", "descent_m", "path_length_m", *BAND_COLUMNS):
        assert f"e.{col}" in with_terrain["run_areas"] and f"NULL::float8 AS {col}" in without["run_areas"]
        assert f"e.{col}" not in with_terrain["resorts"]


def test_run_area_view_keeps_its_mean_height_and_has_no_drawn_direction():
    columns = ld.views(True)["run_areas"]
    assert "e.ele_mean" in columns and "e.flags AS elevation_flags" in columns and "heading_reversed" not in columns


def test_line_views_have_the_p90_grade_too():
    assert "e.p90_grade_pct" in ld.views(True)["runs"]          # so that runs and areas can be compared in the database


def test_run_views_say_line_or_area():
    for terrain in (True, False):           # known without any elevation data
        found = ld.views(terrain)
        assert "'line' AS mapped_as" in found["runs"] and "'line' AS mapped_as" in found["run_routes"]
        assert "'area' AS mapped_as" in found["run_areas"]


def test_line_views_carry_all_sixteen_bands_as_float8():
    assert len(BAND_COLUMNS) == 16
    assert {ld.LINE_ELEVATION.get(c) for c in BAND_COLUMNS} == {"float8"}


def test_old_elevation_gpkg_is_refused_before_loading(tmp_path):
    old = elevation_gpkg(tmp_path / "old.gpkg", ["layer", "osm_key", "ele_min"])
    with pytest.raises(SystemExit, match="Run osm_data/elevation.py first"):
        ld.check_elevation_columns(old)


def test_missing_area_columns_stop_the_load(tmp_path):
    lines_only = list(ld.LINE_ELEVATION)
    with pytest.raises(SystemExit, match="path_length_m.*Run osm_data/elevation.py first"):
        ld.check_elevation_columns(elevation_gpkg(tmp_path / "old.gpkg", ["layer", "osm_key", *lines_only]))


def test_only_the_missing_elevation_columns_are_named(tmp_path):
    complete = list(ld.LINE_ELEVATION | ld.RUN_AREA_ELEVATION)
    ld.check_elevation_columns(elevation_gpkg(tmp_path / "new.gpkg", ["layer", "osm_key", *complete]))
    kept = [c for c in complete if c not in ("slope_over_30_pct", "along_10_20_pct")]
    with pytest.raises(SystemExit) as stop:
        ld.check_elevation_columns(elevation_gpkg(tmp_path / "old.gpkg", ["layer", "osm_key", *kept]))
    assert str(stop.value) == ("old.gpkg has no slope_over_30_pct, along_10_20_pct. "
                               "Run osm_data/elevation.py first.")


def test_terrain_inputs_checks_the_elevation_columns(tmp_path):
    # The manifest matches the merged GeoPackage, so only the missing columns can stop the load.
    merged = tmp_path / ld.INPUT_NAME
    merged.write_bytes(b"")
    old = elevation_gpkg(tmp_path / ld.ELEVATION_NAME, ["layer", "osm_key", "ele_min"])
    old.with_suffix(".json").write_text(json.dumps({"input": file_signature(merged)}))
    (tmp_path / "dem").mkdir()
    (tmp_path / "dem" / "dem_index.gpkg").write_bytes(b"")
    with pytest.raises(SystemExit, match="ski_elevation.gpkg has no .*Run osm_data/elevation.py first"):
        ld.terrain_inputs(tmp_path, merged)


def load_terrain_layers(folder, monkeypatch, run_areas, tile) -> tuple[dict, dict, str]:
    """Build a made-up elevation file and load it, with a stand-in for psql.

    Args:
        folder: Folder for the made-up data and the stand-in; does not exist yet.
        monkeypatch: pytest's fixture.
        run_areas: The run areas of the map (see run_main of test_elevation). It has one run line too.
        tile: What write_plane gets for the ground.

    Returns:
        (tables, rows, indexes):
        tables: per table of the terrain schema the statements that create it and its columns.
        rows: per table the number of rows sent to psql.
        indexes: the script that load_terrain ends with, which creates the indexes.
    """
    out = te.run_main(folder / "data", monkeypatch, lines=[te.line(*te.RUN)], run_areas=run_areas, tiles=[tile])
    psql = folder / "psql"
    psql.write_text('#!/bin/sh\nexec cat > "$0.dump"\n')
    psql.chmod(0o755)
    load_layer, tables, rows, scripts = ld.load_layer, {}, {}, []

    def load(*args, table, **options) -> None:
        """Load a layer and keep what psql got for it."""
        load_layer(*args, table=table, **options)
        dump = (folder / "psql.dump").read_text()
        copied = re.findall(r"^COPY [^\n]* FROM STDIN;\n(.*?)^\\\.$", dump, flags=re.DOTALL | re.MULTILINE)
        rows[table] = sum(block.count("\n") for block in copied)
        tables[table] = re.findall(r"^(?:CREATE TABLE|ALTER TABLE|SELECT AddGeometryColumn).*;$", dump, flags=re.MULTILINE)

    def sql(psql, dbname, script) -> str:
        """Answer the question for a table's number of rows, and write down any other script."""
        count = re.fullmatch(r"SELECT count\(\*\) FROM terrain_new\.(\w+);", script)
        scripts.append(script)
        return str(rows[count[1]]) if count else ""

    with monkeypatch.context() as patch:
        patch.setattr(ld, "load_layer", load)
        patch.setattr(ld, "sql", sql)
        counts = ld.load_terrain(str(psql), "nowhere", {"elevation": out / "ski_elevation.gpkg",
                                                        "dem_index": folder / "data" / "dem" / "dem_index.gpkg"})
    assert counts == rows
    return tables, rows, scripts[-1]


def columns_of(statements: list[str]) -> set[str]:
    """The columns of a table.

    Args:
        statements: What creates the table (see load_terrain_layers).

    Returns:
        Their names, the geometry included.
    """
    text = "\n".join(statements)
    return set(re.findall(r'ADD COLUMN "(\w+)"', text)) | set(re.findall(r"AddGeometryColumn\('\w+','\w+','(\w+)'", text))


needs_ogr2ogr = pytest.mark.skipif(shutil.which("ogr2ogr") is None, reason="needs ogr2ogr")


@needs_ogr2ogr
def test_layers_of_run_areas_are_loaded_also_when_a_map_has_none(tmp_path, monkeypatch):
    filled, rows, _ = load_terrain_layers(tmp_path / "some", monkeypatch, [te.area(100, 100, 400, 190)], {})
    of_areas = ["area_samples", "area_path_samples", "area_paths"]
    assert set(rows) == set(ld.TERRAIN_TABLES) - {"run_features", "run_feature_links"} and all(rows.values())
    level = {"a": 0.0, "b": 0.0}            # without a slope an area has no path
    for name, areas, tile, empty in (("none", [], {}, of_areas), ("level", [te.area(100, 100, 400, 190)], level, of_areas[1:])):
        tables, rows, _ = load_terrain_layers(tmp_path / name, monkeypatch, areas, tile)
        assert [table for table, n in rows.items() if not n] == empty
        assert tables == filled             # the same columns with the same types as with rows


@needs_ogr2ogr
def test_measured_points_of_areas_are_indexed(tmp_path, monkeypatch):
    assert {name: ld.TERRAIN_TABLES[name] for name in ld.TERRAIN_TABLES if name.startswith("area_")} == {
        "area_samples": ("elevation", "area_samples", "POINT"),
        "area_path_samples": ("elevation", "area_path_samples", "POINT"),
        "area_paths": ("elevation", "area_paths", "MULTILINESTRINGZ")}
    tables, _, script = load_terrain_layers(tmp_path / "some", monkeypatch, [te.area(100, 100, 400, 190)], {})
    indexes = re.findall(r"CREATE (?:UNIQUE )?INDEX (\w+) ON terrain_new\.(\w+) (USING gist )?\((.+)\);", script)
    assert len(indexes) == script.count("INDEX")
    for name, table, _, columns in indexes:
        # PostgreSQL refuses an index on a column that is not there: the cells of an area have no part.
        indexed = {column.strip(" ()").removesuffix("::geography") for column in columns.split(",")}
        assert indexed <= columns_of(tables[table]), name
    assert [index for index in indexes if index[1].startswith("area_")] == [
        ("area_samples_key", "area_samples", "", "layer, osm_key, seq"),
        ("area_samples_geom", "area_samples", "USING gist ", "geom"),
        ("area_path_samples_key", "area_path_samples", "", "layer, osm_key, part, seq"),
        ("area_path_samples_geom", "area_path_samples", "USING gist ", "geom"),
        ("area_paths_key", "area_paths", "", "layer, osm_key"),
        ("area_paths_geom", "area_paths", "USING gist ", "geom")]
