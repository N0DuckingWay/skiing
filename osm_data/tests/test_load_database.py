"""Tests for load_database.py: the elevation columns of the ski views, the check for old files, the
tables of the elevation layers, and whole loads of a small map.

Only the whole loads need PostgreSQL, and are skipped without it. For the rest the views are checked as
SQL text, and a stand-in for psql writes down what ogr2ogr sends it.

Run with:  python -m pytest osm_data/tests
"""

import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pyogrio
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import db_fixtures as dbf  # noqa: E402
import feature_ids  # noqa: E402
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


def test_views_look_for_an_id_in_their_own_layer():
    for terrain in (True, False):
        found = ld.views(terrain)
        for name, layer in (("runs", "lines"), ("lifts", "lines"), ("run_areas", "multipolygons")):
            assert f"ids.layer = '{layer}' AND ids.fid = t.fid" in found[name] and "ids.feature_id" in found[name]
        assert "feature_id" not in found["run_routes"] + found["resorts"]


# ---------------------------------------------------------------- resort names

def test_run_views_have_the_resort_with_and_without_the_names_file():
    with_names, without = ld.views(True, resorts=True), ld.views(True)
    for view, layer in (("runs", "lines"), ("run_areas", "multipolygons"), ("run_routes", "multilinestrings")):
        assert "rr.resort, rr.resort_source, rr.resort_closed" in with_names[view] and f"rr.layer = '{layer}'" in with_names[view]
        assert "NULL::text AS resort, NULL::text AS resort_source, NULL::integer AS resort_closed" in without[view] and "rr." not in without[view]
    assert "resort_source" not in with_names["lifts"] + with_names["resorts"]


def test_the_columns_of_the_resort_names_are_read_from_the_file(tmp_path):
    names = tmp_path / ld.RESORTS_NAME
    pyogrio.write_dataframe(pd.DataFrame({"resort": ["Alta"], "resort_closed": [0]}), names, layer="run_resorts")
    assert ld.resort_columns(names) == {"fid", "resort", "resort_closed"}


def test_resort_names_of_another_map_are_left_out(tmp_path, caplog, monkeypatch):
    gpkg, names = tmp_path / ld.INPUT_NAME, tmp_path / ld.RESORTS_NAME
    gpkg.write_bytes(b"map")
    assert ld.resort_input(gpkg) is None                        # not made yet
    names.write_bytes(b"names")
    monkeypatch.setattr(ld, "resort_columns", lambda path: ld.RESORT_COLUMNS)
    names.with_suffix(".json").write_text(json.dumps({"input": file_signature(gpkg)}))
    assert ld.resort_input(gpkg) == names
    monkeypatch.setattr(ld, "resort_columns", lambda path: {"resort", "resort_source"})
    assert ld.resort_input(gpkg) is None and "older" in caplog.text      # made before resorts could be closed
    gpkg.write_bytes(b"a newer map")
    assert ld.resort_input(gpkg) is None and "resort_names.py" in caplog.text


# ---------------------------------------------------------------- whole loads

def load(data: Path, dbname: str, monkeypatch) -> None:
    """Load <data>/out/ski_nature_merged.gpkg into a database."""
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", ["load_database.py", "--data-dir", str(data), "--dbname", dbname])
        ld.main()


def small_map(data: Path, area_way: str = "10", snapshot: str = dbf.SNAPSHOT) -> None:
    """Write a map with two runs, a lift and two run areas.

    Args:
        data: The data folder.
        area_way: The OSM way of the first area.
        snapshot: The moment the map is of.
    """
    (data / "out").mkdir(exist_ok=True)
    line = te.shapely.LineString([(-106.0, 39.6), (-106.0, 39.61)])
    dbf.write_map(data / "out" / ld.INPUT_NAME, lines=[
        {"osm_id": "10", "geometry": line, "piste_type": "downhill", "piste_difficulty": "easy", "name": "Line"},
        {"osm_id": "11", "geometry": line, "aerialway": "gondola", "name": "Lift"},
        {"osm_id": "12", "geometry": line, "piste_type": "downhill", "merged_ids": "w12;w13"}], areas=[
        {"osm_way_id": area_way, "geometry": dbf.square(-106.0, 39.6), "piste_type": "downhill", "name": "Bowl",
         "piste_difficulty": "expert"},
        {"osm_id": "20", "geometry": dbf.square(-105.9, 39.6), "piste_type": "downhill"}], snapshot=snapshot)


IDS = "SELECT feature_id, fid, name FROM ski.{} ORDER BY fid"


@dbf.needs_database
def test_lines_and_areas_with_the_same_fid_have_their_own_ids(tmp_path, monkeypatch):
    small_map(tmp_path)
    with dbf.temp_database() as name:
        load(tmp_path, name, monkeypatch)
        assert dbf.query(name, IDS.format("runs")) == [["w10", "1", "Line"], ["w12", "3", ""]]
        assert dbf.query(name, IDS.format("lifts")) == [["w11", "2", "Lift"]]
        assert dbf.query(name, IDS.format("run_areas")) == [["w10-2", "1", "Bowl"], ["r20", "2", ""]]
        assert dbf.query(name, "SELECT feature_id, kind, status, detail, GeometryType(last_geom) FROM registry.features "
                               "ORDER BY 1") == [
            ["r20", "run_area", "active", "", "MULTIPOLYGON"], ["w10", "run", "active", "easy", "LINESTRING"],
            ["w10-2", "run_area", "active", "expert", "MULTIPOLYGON"], ["w11", "lift", "active", "gondola", "LINESTRING"],
            ["w12", "run", "active", "", "LINESTRING"]]
        # The same for the view of the surroundings, which this small map has no file for.
        dbf.query(name, """CREATE SCHEMA IF NOT EXISTS terrain; CREATE TABLE terrain.run_features (layer text, osm_key text);
            INSERT INTO terrain.run_features VALUES ('lines', 'w10'), ('multipolygons', 'w10'), ('multipolygons', 'r20'),
            ('multilinestrings', 'r5')""")
        assert dbf.query(name, f"SELECT layer, osm_key, feature_id FROM ({ld.RUN_FEATURES_VIEW}) v ORDER BY 1, 2") == [
            ["lines", "w10", "w10"], ["multilinestrings", "r5", ""], ["multipolygons", "r20", "r20"],
            ["multipolygons", "w10", "w10-2"]]
        dbf.query(name, "DROP TABLE terrain.run_features")
        # The first area is drawn again as another way: the same name and place, so the same id.
        small_map(tmp_path, area_way="99", snapshot="2026-02-01T00:00:00Z")
        load(tmp_path, name, monkeypatch)
        assert dbf.query(name, IDS.format("run_areas")) == [["w10-2", "1", "Bowl"], ["r20", "2", ""]]
        assert dbf.query(name, IDS.format("runs"))[0][0] == "w10"
        assert dbf.query(name, "SELECT osm_id FROM registry.feature_members WHERE feature_id = 'w10-2' "
                               "AND last_seen_snapshot IS NULL") == [["99"]]


@dbf.needs_database
def test_registry_made_before_run_areas_had_ids_takes_them(tmp_path, monkeypatch):
    small_map(tmp_path)
    kinds = "SELECT kind, count(*) FROM registry.features GROUP BY 1 ORDER BY 1"
    with dbf.temp_database() as name:
        with monkeypatch.context() as patch:            # a load as it was then: only runs and lifts
            patch.setattr(feature_ids, "KINDS", ("run", "lift"))
            load(tmp_path, name, monkeypatch)
        dbf.query(name, "ALTER TABLE registry.features DROP CONSTRAINT features_kind_check, "
                        "ADD CONSTRAINT features_kind_check CHECK (kind IN ('run', 'lift'));"
                        "UPDATE osm.load_info SET signature = '{}'")
        assert dbf.query(name, kinds) == [["lift", "1"], ["run", "2"]]
        load(tmp_path, name, monkeypatch)
        assert dbf.query(name, kinds) == [["lift", "1"], ["run", "2"], ["run_area", "2"]]
        assert dbf.query(name, "SELECT feature_id, rule FROM registry.match_log WHERE kind = 'run' ORDER BY loaded_at, 1") == [
            ["w10", "new"], ["w12", "new"], ["w10", "exact"], ["w12", "exact"]]
        assert len((tmp_path / "out" / "feature_ids_review.csv").read_text().splitlines()) == 3    # both areas, and the header


@dbf.needs_database
def test_review_files_stay_when_nothing_changed(tmp_path, monkeypatch):
    small_map(tmp_path)
    review = tmp_path / "out" / "feature_ids_review.csv"
    with dbf.temp_database() as name:
        load(tmp_path, name, monkeypatch)
        first = review.read_text()
        assert len(first.splitlines()) == 6         # every id is new
        dbf.query(name, "UPDATE osm.load_info SET signature = '{}'")
        load(tmp_path, name, monkeypatch)           # every id is found again exactly
        assert review.read_text() == first
        assert dbf.query(name, "SELECT rule, count(*) FROM registry.match_log GROUP BY 1 ORDER BY 1") == [["exact", "5"], ["new", "5"]]


@dbf.needs_database
def test_loader_from_before_run_areas_had_ids_fails_without_a_change(tmp_path, monkeypatch):
    small_map(tmp_path)
    with dbf.temp_database() as name:
        load(tmp_path, name, monkeypatch)
        # What that loader did in one transaction: it closed the members it had not staged, then dropped the schema.
        with pytest.raises(SystemExit, match="cannot drop schema osm"):
            dbf.query(name, f"""BEGIN; UPDATE registry.feature_members SET last_seen_snapshot = now();
                {"".join(f"DROP VIEW IF EXISTS ski.{view};" for view in ld.VIEWS)}
                DROP TABLE IF EXISTS {", ".join(f"osm.{t}" for t in [*ld.LAYERS, "load_info", "feature_ids"])};
                DROP SCHEMA osm; COMMIT;""")
        assert dbf.query(name, "SELECT count(*) FROM registry.feature_members WHERE last_seen_snapshot IS NULL") == [["6"]]
        assert dbf.query(name, IDS.format("run_areas")) == [["w10-2", "1", "Bowl"], ["r20", "2", ""]]


@dbf.needs_database
def test_resort_names_reach_the_run_views_and_go_when_the_file_goes(tmp_path, monkeypatch):
    small_map(tmp_path)
    gpkg = tmp_path / "out" / ld.INPUT_NAME
    names = gpkg.with_name(ld.RESORTS_NAME)
    table = pd.DataFrame({"layer": ["lines", "lines", "multipolygons"], "osm_key": ["w10", "w12", "w10"],
                          "resort": ["Alta", None, "Bowl Resort"], "resort_source": ["near_outline", None, "group_site"],
                          "resort_closed": [0, 0, 1]})
    pyogrio.write_dataframe(table, names, layer="run_resorts")
    names.with_suffix(".json").write_text(json.dumps({"input": file_signature(gpkg)}))
    ask = "SELECT resort, resort_source, resort_closed FROM ski.{} ORDER BY fid"
    with dbf.temp_database() as name:
        load(tmp_path, name, monkeypatch)
        assert dbf.query(name, ask.format("runs")) == [["Alta", "near_outline", "0"], ["", "", "0"]]
        assert dbf.query(name, ask.format("run_areas")) == [["Bowl Resort", "group_site", "1"], ["", "", ""]]
        names.unlink()
        load(tmp_path, name, monkeypatch)
        assert dbf.query(name, ask.format("runs")) == [["", "", ""], ["", "", ""]]
